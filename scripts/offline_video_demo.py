"""임의의 영상(예: AI-Hub CCTV)을 '영상 전체를 보고' 판정하는 오프라인 데모.

UCF 테스트셋 평가(inference.py / localization_demo.py)와 같은 방식이다:
  - 16프레임마다 CLIP 특징 1개, 영상 전체 특징을 한 번에 모델에 넣음 (각 시점이 앞뒤 장면을 모두 참고)
  - 이상 점수 = 1 - P(normal), 16프레임 단위로 펼쳐 프레임 점수로 사용
실시간 데모(live_demo.py)와 달리 과거만 보는 제약, 건너뛰기, 지수평활이 없다.

특징은 (1) --features 로 이미 뽑아 둔 .npy 를 주거나, (2) 영상에서 직접 뽑는다.
직접 뽑을 때 기본값은 prepare_cctv_dataset.py와 같은 방식(CLIP 기본 전처리: PIL로 짧은 변 224 축소 후
가운데 224 crop, 16프레임 창의 가운데 프레임 = offset 8)이고, UCF 방식은 --crop 256_center --offset 0.

AI-Hub 라벨(JSON)을 --label 로 주면 정답 구간(event_frame)을 그래프·영상에 표시하고 AUC/IoU를 계산한다.

출력 (--out_dir):  <이름>.png (점수 그래프), <이름>_demo.mp4 (판정 영상), <이름>_scores.csv, summary.json

사용 예 (저장소 루트):
    python scripts/offline_video_demo.py --checkpoint save/ucf-.../model.pth --personalization_type low_rank \
        --video ~/aihub_videos/E03_010.mp4 --label path/E03_010.json
    # 여러 개
    python scripts/offline_video_demo.py ... --video a.mp4 b.mp4 --label a.json b.json
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np

STRIDE = 16


def read_label(path, n_frames_hint=None):
    """AI-Hub JSON -> (event 구간 목록 [(s, e)], 설명). 없으면 ([], '')."""
    if not path:
        return [], ''
    with open(os.path.expanduser(path), encoding='utf-8') as f:
        d = json.load(f)
    ann = d.get('annotations', {})
    return [tuple(map(int, se)) for se in ann.get('event_frame', [])], ann.get('event_class', '')


def encode_video(clip_model, path, crop, offset, device, batch=64):
    """16프레임마다 1장을 골라 CLIP 특징을 만든다. crop='clip_center'는 CLIP 기본 전처리(PIL)와 동일."""
    import cv2
    import torch
    from PIL import Image

    if crop == 'clip_center':
        from utils.clip.clip import _transform
        tf = _transform(clip_model.visual.input_resolution)

        def prep(f):
            return tf(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    else:
        from scripts.gradcam import CROPS, preprocess
        c = {k[0]: k for k in CROPS}[crop]

        def prep(f):
            return preprocess(f, c)[0]

    cap = cv2.VideoCapture(os.path.expanduser(path))
    if not cap.isOpened():
        raise SystemExit(f'영상을 열 수 없습니다: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dtype = clip_model.visual.conv1.weight.dtype
    xs, out, i = [], [], 0

    def flush():
        if xs:
            with torch.no_grad():
                out.append(clip_model.encode_image(torch.stack(xs).to(device, dtype=dtype)).float().cpu().numpy())
            xs.clear()

    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % STRIDE == offset:
            xs.append(prep(f))
            if len(xs) >= batch:
                flush()
        i += 1
    flush()
    cap.release()
    return np.concatenate(out), i, fps


def build_parser():
    from utils import config
    p = config.parser
    g = p.add_argument_group('offline video demo')
    g.add_argument('--video', nargs='+', required=True)
    g.add_argument('--label', nargs='*', default=[], help='영상과 같은 순서의 AI-Hub 라벨 JSON (선택)')
    g.add_argument('--features', nargs='*', default=[], help='이미 뽑아 둔 특징 .npy (영상과 같은 순서, 선택)')
    g.add_argument('--crop', default='clip_center', help='clip_center(AI-Hub 저장 방식) | 256_center(UCF 방식) ...')
    g.add_argument('--offset', type=int, default=8, help='16프레임 창에서 쓸 프레임 (AI-Hub 저장 방식 8, UCF 0)')
    g.add_argument('--threshold', default='0.5', help="숫자 또는 'auto'(라벨이 있을 때 이 영상 F1 최대값, 시각화용)")
    g.add_argument('--norm', choices=['none', 'video'], default='none')
    g.add_argument('--smooth', type=int, default=1)
    g.add_argument('--min_seg', type=int, default=2)
    g.add_argument('--merge_gap', type=int, default=1)
    g.add_argument('--no_video', action='store_true', help='판정 영상 만들지 않기 (그래프·csv만)')
    g.add_argument('--hide_class', action='store_true', help="배너에 이상 종류 이름 없이 'ANOMALY'만 표시")
    g.add_argument('--classes', nargs='+', default=None,
                   help="클래스 문장을 직접 지정 (첫 번째가 정상). 예: --classes normal abnormal  "
                        "(학습과 다른 목록이면 이상 점수 자체가 달라짐)")
    g.add_argument('--out_dir', default='artifacts/offline_demo')
    return p


def main():
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    from fed.server import CCTV_LABEL_MAP, UCF_LABEL_MAP, XD_LABEL_MAP
    from scripts.localization_demo import (best_f1_threshold, frame_iou, load_model, normalize_video, plot_video,
                                           predict_video, render_overlay, scores_to_segments, segments_to_mask, smooth)
    from utils.tools import get_prompt_text, process_split

    args = build_parser().parse_args()
    if args.checkpoint is None:
        raise SystemExit('--checkpoint 를 지정하세요')
    if args.label and len(args.label) != len(args.video):
        raise SystemExit('--label 개수는 --video 개수와 같아야 합니다')
    if args.features and len(args.features) != len(args.video):
        raise SystemExit('--features 개수는 --video 개수와 같아야 합니다')
    os.makedirs(args.out_dir, exist_ok=True)
    device = f'cuda:{args.cuda}' if torch.cuda.is_available() else 'cpu'
    label_map = {'ucf': UCF_LABEL_MAP, 'xd': XD_LABEL_MAP, 'cctv': CCTV_LABEL_MAP}[args.dataset]
    prompt_text = list(args.classes) if args.classes else get_prompt_text(dict(label_map))
    if args.classes:
        print(f'클래스 목록 직접 지정: {prompt_text} (첫 번째 = 정상)')
    model, use_pers = load_model(args, device)

    summary = {'checkpoint': args.checkpoint, 'crop': args.crop, 'offset': args.offset, 'videos': {}}
    for k, vpath in enumerate(args.video):
        name = os.path.splitext(os.path.basename(vpath))[0]
        if args.features:
            feats = np.load(os.path.expanduser(args.features[k])).astype(np.float32)
            import cv2
            cap = cv2.VideoCapture(os.path.expanduser(vpath))
            n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            src = 'features file'
        else:
            feats, n_frames, fps = encode_video(model.clipmodel, vpath, args.crop, args.offset, device)
            src = f'encoded ({args.crop}, offset {args.offset})'
        T = len(feats)
        vis, ln = process_split(feats, args.visual_length)
        with torch.no_grad():
            score, probs = predict_video(model, torch.from_numpy(np.ascontiguousarray(vis)), torch.tensor([ln]),
                                         prompt_text, device, use_pers, args.visual_length)

        events, ev_cls = read_label(args.label[k]) if args.label else ([], '')
        gt = np.zeros(T * STRIDE, bool)
        for s, e in events:
            gt[max(0, s):min(len(gt), e)] = True

        s_disp = smooth(score, args.smooth)
        if args.norm == 'video':
            s_disp = normalize_video(s_disp)
        frame_scores = np.repeat(s_disp, STRIDE)
        raw_frames = np.repeat(score, STRIDE)

        if str(args.threshold).lower() == 'auto':
            if not gt.any():
                raise SystemExit("--threshold auto 는 라벨이 있어야 합니다")
            thr, _ = best_f1_threshold(frame_scores, gt)
        else:
            thr = float(args.threshold)
        segs = scores_to_segments(s_disp, thr, args.min_seg, args.merge_gap)
        segs_f = [(a * STRIDE, b * STRIDE) for a, b in segs]
        iou = frame_iou(segments_to_mask(segs_f, len(gt)), gt) if gt.any() else None

        snip_cls = probs[:, 1:].argmax(1) + 1
        frame_classes = np.repeat([prompt_text[c] for c in snip_cls], STRIDE)
        if segs:
            in_seg = segments_to_mask(segs, T)
            pred_cls = prompt_text[int(probs[in_seg, 1:].mean(0).argmax()) + 1]
        else:
            pred_cls = prompt_text[0]

        entry = {'source': src, 'frames': int(n_frames), 'fps': round(float(fps), 2), 'snippets': int(T),
                 'gt_events': events, 'gt_class': ev_cls, 'pred_class': pred_cls, 'threshold': float(thr),
                 'segments_sec': [[round(a / fps, 1), round(b / fps, 1)] for a, b in segs_f],
                 'max_score': float(score.max()),
                 'share_snippets_over_threshold': float((s_disp >= thr).mean())}
        if gt.any() and (~gt).any():
            entry['frame_auc'] = float(roc_auc_score(gt, raw_frames))
            entry['frame_ap'] = float(average_precision_score(gt, raw_frames))
            entry['median_score_event'] = float(np.median(raw_frames[gt]))
            entry['median_score_normal'] = float(np.median(raw_frames[~gt]))
            entry['share_event_over_threshold'] = float((frame_scores[gt] >= thr).mean())
            entry['share_normal_over_threshold'] = float((frame_scores[~gt] >= thr).mean())
            entry['frame_iou'] = iou
        summary['videos'][name] = entry

        with open(os.path.join(args.out_dir, f'{name}_scores.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['snippet', 'start_frame', 'sec', 'score', 'display_score', 'top_class', 'gt'])
            for t in range(T):
                w.writerow([t, t * STRIDE, round(t * STRIDE / fps, 2), f'{score[t]:.4e}', f'{s_disp[t]:.4e}',
                            prompt_text[snip_cls[t]], int(gt[t * STRIDE: (t + 1) * STRIDE].any())])

        if args.hide_class:
            pred_cls = 'anomaly' if segs else 'normal'
            entry['pred_class'] = pred_cls
        extra = f'GT: {ev_cls or "-"}   pred: {pred_cls}' + (
            f"   AUC {entry['frame_auc']:.2f}" if 'frame_auc' in entry else '') + (
            f'   IoU {iou:.2f}' if iou is not None else '')
        plot_video(os.path.join(args.out_dir, f'{name}.png'), name, frame_scores, gt, segs_f, thr, extra,
                   ylabel='relative score (per-video)' if args.norm == 'video' else 'anomaly score')
        if not args.no_video:
            render_overlay(os.path.expanduser(vpath), os.path.join(args.out_dir, f'{name}_demo.mp4'),
                           frame_scores, gt, frame_classes, thr, show_class=not args.hide_class)

        msg = f'[{name}] 스니펫 {T}개 | 최고 점수 {score.max():.3f} | 기준 {thr:.3g} 이상 {entry["share_snippets_over_threshold"]:.0%}'
        if 'frame_auc' in entry:
            msg += (f" | AUC {entry['frame_auc']:.3f} | 싸움 구간 중앙값 {entry['median_score_event']:.3g}"
                    f" / 평상시 {entry['median_score_normal']:.3g}"
                    f" | 기준 이상 비율: 싸움 {entry['share_event_over_threshold']:.0%}, 평상시 {entry['share_normal_over_threshold']:.0%}")
        print(msg)
        if segs_f:
            print('   ANOMALY 구간(초): ' + ', '.join(f'{a}~{b}' for a, b in entry['segments_sec']))

    with open(os.path.join(args.out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'결과: {args.out_dir}/')


if __name__ == '__main__':
    main()