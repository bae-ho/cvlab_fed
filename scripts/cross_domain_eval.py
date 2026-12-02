"""UCF-Crime으로 학습한 모델을 다른 도메인(AI-Hub CCTV 싸움, 연구실 녹화)에서 평가만 한다 (학습 없음).

실험 계획: docs/plans/active/2026-12-01-ucf-model-cross-domain-evaluation.md

1단계 (다운로드 없이 저장된 특징 사용)
  - UCF-Crime 테스트셋, AI-Hub 싸움 저장 특징(data/CCTVClipFeatures/Fight), 연구실 녹화 영상을 같은 모델에 넣어
    스니펫별 이상 점수 1 - P(normal)을 계산한다. 프롬프트는 UCF 14개 클래스를 그대로 쓴다 (inference.py와 같은 순서).
  - GT가 있으면 영상별 frame ROC-AUC, 전체 frame ROC-AUC/AP, 이상·정상 구간 점수 중앙값을 낸다.
  - scripts/domain_gap.py와 같은 계산으로 UCF 특징 은행에 대한 최근접 코사인 중앙값을 낸다 (특징 입력 버전).
2단계 (--stage 2, AI-Hub VS_싸움.zip / VL_싸움.zip 다운로드 후)
  - Validation 영상을 (a) 저장 특징과 같은 방식(CLIP 기본 전처리, 16프레임 창의 가운데 프레임)과
    (b) UCF 특징과 같은 방식(256 축소 후 가운데 224, 첫 프레임)으로 다시 인코딩해 1단계 결과와 비교한다.

사용 예 (저장소 루트):
    python scripts/cross_domain_eval.py --stage 1
    python scripts/cross_domain_eval.py --stage 2 --vs_zip <VS_싸움.zip> --vl_zip <VL_싸움.zip> --reencode E03_029 E03_030
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np

STRIDE = 16
UCF_LABEL_MAP = {'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault',
                 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting',
                 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting',
                 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'}

PREPROCESS_TABLE = [
    # (항목, UCF 저장 특징, AI-Hub 저장 특징(prepare_cctv_dataset.py), 근거)
    ('크기 조정', '짧은 변 256 (cv2 bicubic)', '짧은 변 224 (PIL bicubic, CLIP 기본 _transform)',
     'scripts/gradcam.py preprocess / utils/clip/clip.py _transform'),
    ('자르기', '가운데 224x224', '가운데 224x224', '같은 가운데 자르기지만 축소 배율이 달라 시야 범위가 다름 (256 기준은 가장자리 12.5% 더 잘림)'),
    ('프레임 위치', '16프레임 창의 첫 프레임 (offset 0)', '16프레임 창의 가운데 프레임 (offset 8)',
     'scripts/domain_gap.py --offset 0 / prepare_cctv_dataset.py decode_sampled_frames'),
    ('저장 정밀도', 'float (원본 배포 특징)', 'float16', 'np.save 직전 to(torch.float16)'),
    ('스니펫 수', '-', '전체 프레임 // 16 (마지막 불완전 창 버림)', 'decode_sampled_frames'),
]


# ---------------------------------------------------------------- model
def load_model(args, device):
    import torch
    from utils import config
    from utils.model import Model
    cfg = config.parser.parse_args([])
    model = Model(cfg.embed_dim, cfg.visual_length, cfg.prompt_prefix, cfg.prompt_postfix, cfg.visual_width,
                  cfg.visual_layers, cfg.visual_head, cfg.attn_window, device,
                  personalization_type=args.personalization_type, personalized_rank=args.personalized_rank,
                  personalized_alpha=cfg.personalized_alpha, pel_projection=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    return model, cfg.visual_length


def score_features(model, feat, visual_length, device):
    """inference.py 루프와 같은 계산: process_split -> 256 길이 조각 -> 1 - softmax[:, normal]. 반환 (T,)"""
    import torch
    from utils.tools import process_split, get_prompt_text
    prompt_text = get_prompt_text(UCF_LABEL_MAP)
    x, length = process_split(np.asarray(feat, dtype=np.float32), visual_length)
    x = torch.tensor(x).to(device)
    if length < visual_length:
        x = x.unsqueeze(0)
    lengths, rem = [], length
    for _ in range(int(length / visual_length) + 1):
        lengths.append(min(rem, visual_length))
        rem -= min(rem, visual_length)
    with torch.no_grad():
        logits = model(x, prompt_text, torch.tensor(lengths, dtype=torch.int), use_personalization=False)
    logits = logits.reshape(-1, logits.shape[-1])[:length]
    return (1 - logits.softmax(dim=-1)[:, 0]).float().cpu().numpy()


# ---------------------------------------------------------------- metrics
def gt_from_events(num_clips, event_frame):
    """prepare_cctv_dataset.build_lists와 같은 규칙 (1부터 세는 프레임, 양 끝 포함)."""
    n = num_clips * STRIDE
    g = np.zeros(n, dtype=np.float32)
    for s, e in event_frame:
        s, e = max(0, int(s) - 1), min(n - 1, int(e) - 1)
        if e >= s:
            g[s:e + 1] = 1
    return g


def frame_metrics(scores, gt):
    from sklearn.metrics import roc_auc_score, average_precision_score
    f = np.repeat(scores, STRIDE)[:len(gt)]
    gt = gt[:len(f)]
    out = {'frames': int(len(gt)), 'anomaly_frame_ratio': float(gt.mean())}
    both = 0 < gt.sum() < len(gt)
    out['frame_auc'] = float(roc_auc_score(gt, f)) if both else None
    out['frame_ap'] = float(average_precision_score(gt, f)) if gt.sum() > 0 else None
    out['median_score_anomaly'] = float(np.median(f[gt == 1])) if gt.sum() > 0 else None
    out['median_score_normal'] = float(np.median(f[gt == 0])) if (gt == 0).sum() > 0 else None
    return out


def _flat_metrics(f, gt):
    """이어 붙인 frame 점수와 GT로 전체 지표 계산 (inference.py와 같은 방식)."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    return {'frames': int(len(gt)), 'anomaly_frame_ratio': float(gt.mean()),
            'frame_auc': float(roc_auc_score(gt, f)) if 0 < gt.sum() < len(gt) else None,
            'frame_ap': float(average_precision_score(gt, f)) if gt.sum() > 0 else None,
            'median_score_anomaly': float(np.median(f[gt == 1])) if gt.sum() > 0 else None,
            'median_score_normal': float(np.median(f[gt == 0])) if (gt == 0).sum() > 0 else None}


def score_stats(scores):
    return {'snippets': int(len(scores)), 'median_score': float(np.median(scores)),
            'p90_score': float(np.percentile(scores, 90)), 'share_above_0.5': float((scores > 0.5).mean())}


# ---------------------------------------------------------------- data
def load_manifest(path, label):
    rows = []
    with open(path, encoding='utf-8') as fp:
        for line in fp:
            if line.strip():
                e = json.loads(line)
                if e['label'] == label:
                    rows.append(e)
    return rows


def stem_of(manifest_path):
    """data/CCTVClipFeatures/Fight/x_E03_028.npy -> E03_028 (slugify('싸움') == 'x')"""
    return os.path.splitext(os.path.basename(manifest_path))[0].split('_', 1)[1]


def nn_summary(feats, bank, device):
    from scripts.domain_gap import nn_cos
    s, _ = nn_cos(feats, bank, device=device)
    return {'nn_cos_median': float(np.median(s)), 'nn_cos_p10': float(np.percentile(s, 10)),
            'nn_cos_p90': float(np.percentile(s, 90))}, s


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(v, d=3):
    return '-' if v is None else f'{v:.{d}f}'


# ---------------------------------------------------------------- stage 1
def stage1(args, device):
    import pandas as pd
    import torch
    from scripts.domain_gap import load_ucf_bank, nn_cos, encode_video

    model, vlen = load_model(args, device)
    out = {'checkpoint': args.checkpoint, 'personalization_type': args.personalization_type,
           'inference_mode': 'global', 'prompts': list(UCF_LABEL_MAP.values()),
           'preprocess_comparison': [dict(zip(['item', 'ucf_stored', 'aihub_stored', 'source'], r))
                                     for r in PREPROCESS_TABLE]}

    # (1) UCF 테스트셋
    print('[1] UCF-Crime 테스트셋 점수 계산')
    df = pd.read_csv(args.ucf_test_list)
    gt_all = np.load(args.ucf_gt)
    pv, off = [], 0
    ucf_rows = []
    for _, row in df.iterrows():
        f = np.load(row['path'])
        sc = score_features(model, f, vlen, device)
        g = gt_all[off: off + len(f) * STRIDE]
        off += len(f) * STRIDE
        pv.append((sc, g))
        m = frame_metrics(sc, g)
        ucf_rows.append({'group': 'ucf_test', 'video': os.path.basename(row['path']), 'label': row['label'], **m})
    assert off == len(gt_all), f'UCF GT 길이 불일치: {off} vs {len(gt_all)}'
    ucf = _flat_metrics(np.concatenate([np.repeat(s, STRIDE) for s, _ in pv]), gt_all)
    ucf['videos'] = len(df)
    ucf_anom = [r for r in ucf_rows if r['frame_auc'] is not None]
    ucf['median_per_video_auc_anomalous_videos'] = float(np.median([r['frame_auc'] for r in ucf_anom]))
    fight = [r for r in ucf_anom if r['label'] in ('Fighting', 'Assault')]
    ucf['median_per_video_auc_fighting_assault'] = float(np.median([r['frame_auc'] for r in fight]))
    out['ucf_test'] = ucf
    print(f"    frame AUC {ucf['frame_auc']:.4f} AP {ucf['frame_ap']:.4f} (저장된 값 0.850/0.244와 비교)")

    # (2) AI-Hub 싸움 저장 특징
    print('[2] AI-Hub CCTV 싸움 저장 특징 점수 계산')
    entries = load_manifest(args.manifest, 'Fight')
    aihub_rows, pv, feats_all, gts_snip = [], [], [], []
    for e in entries:
        f = np.load(e['path'])
        sc = score_features(model, f, vlen, device)
        g = gt_from_events(e['num_clips'], e['event_frame'])
        pv.append((sc, g))
        feats_all.append(f.astype(np.float32))
        gts_snip.append(g.reshape(-1, STRIDE).max(1))
        m = frame_metrics(sc, g)
        aihub_rows.append({'group': 'aihub_fight', 'video': stem_of(e['path']), 'split': e['split'],
                           'event_frame': json.dumps(e['event_frame']), 'snippets': len(sc), **m,
                           'score_rise': (m['median_score_anomaly'] - m['median_score_normal'])
                           if m['median_score_normal'] is not None else None,
                           'max_score': float(sc.max())})
    aihub = _flat_metrics(np.concatenate([np.repeat(s, STRIDE) for s, _ in pv]), np.concatenate([g for _, g in pv]))
    aihub['videos'] = len(entries)
    va = [r['frame_auc'] for r in aihub_rows if r['frame_auc'] is not None]
    aihub['median_per_video_auc'] = float(np.median(va))
    aihub['videos_with_auc'] = len(va)
    aihub['videos_auc_above_0.5'] = int(sum(a > 0.5 for a in va))
    val = [(s, g) for (s, g), e in zip(pv, entries) if e['split'] == 'Validation']
    aihub['validation_only'] = _flat_metrics(np.concatenate([np.repeat(s, STRIDE) for s, _ in val]),
                                             np.concatenate([g for _, g in val]))
    out['aihub_fight_stored'] = aihub
    print(f"    frame AUC {aihub['frame_auc']:.4f} AP {aihub['frame_ap']:.4f}, 영상별 AUC 중앙값 {aihub['median_per_video_auc']:.3f}")

    # (3) 연구실 녹화
    print('[3] 연구실 녹화 인코딩(256_center, offset 0)과 점수 계산')
    from utils.clip import clip
    clip_model, _ = clip.load('ViT-B/16', device)
    clip_model.eval()
    lab_feats = {}
    for p in args.lab_videos:
        lf = encode_video(clip_model, p, '256_center', 0, device)
        lab_feats[os.path.basename(p)] = lf
        sc = score_features(model, lf, vlen, device)
        out.setdefault('lab', {})[os.path.basename(p)] = score_stats(sc)
        np.save(os.path.join(args.out_dir, f'lab_scores_{os.path.splitext(os.path.basename(p))[0]}.npy'), sc)

    # 최근접 코사인 (domain_gap.py와 같은 은행, 같은 seed/기준선 영상 수)
    print('[4] UCF 특징 은행 최근접 코사인')
    bank, bank_vid, _, names, _ = load_ucf_bank(args.ucf_test_list, args.ucf_gt)
    rng = np.random.default_rng(args.seed)
    base_ids = rng.choice(len(names), size=min(args.baseline_videos, len(names)), replace=False)
    base = np.concatenate([nn_cos(bank[bank_vid == v], bank, bank_vid, v, device)[0] for v in base_ids])
    nn = {'ucf_baseline': {'nn_cos_median': float(np.median(base)), 'nn_cos_p10': float(np.percentile(base, 10)),
                           'nn_cos_p90': float(np.percentile(base, 90)), 'previous_result': 0.868}}
    fa = np.concatenate(feats_all)
    ga = np.concatenate(gts_snip).astype(bool)
    nn['aihub_fight_stored'], s = nn_summary(fa, bank, device)
    nn['aihub_fight_stored']['nn_cos_median_event_snippets'] = float(np.median(s[ga]))
    nn['aihub_fight_stored']['nn_cos_median_non_event_snippets'] = float(np.median(s[~ga]))
    nn['aihub_fight_stored']['share_below_baseline_p10'] = float((s < nn['ucf_baseline']['nn_cos_p10']).mean())
    for k, lf in lab_feats.items():
        nn[f'lab:{k}'], s = nn_summary(lf, bank, device)
        nn[f'lab:{k}']['share_below_baseline_p10'] = float((s < nn['ucf_baseline']['nn_cos_p10']).mean())
        nn[f'lab:{k}']['previous_result'] = 0.762 if k == 'raw_assault.mp4' else None
    out['nn_cosine_to_ucf'] = nn

    # 젯슨 데모 후보: 정상 구간이 충분하고(≥20%) 이상 구간에서 점수가 뚜렷이 오르는 영상
    cand = [r for r in aihub_rows if r['frame_auc'] is not None and r['anomaly_frame_ratio'] <= 0.8]
    cand.sort(key=lambda r: (r['frame_auc'] + r['score_rise']), reverse=True)
    out['demo_candidates'] = [{k: r[k] for k in ('video', 'split', 'event_frame', 'frame_auc', 'median_score_anomaly',
                                                  'median_score_normal', 'score_rise', 'anomaly_frame_ratio')}
                              for r in cand[:5]]

    write_csv(os.path.join(args.out_dir, 'per_video.csv'), ucf_rows + aihub_rows)
    with open(os.path.join(args.out_dir, 'summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(out, fp, ensure_ascii=False, indent=2)
    print_stage1(out)


def print_stage1(o):
    u, a, nn = o['ucf_test'], o['aihub_fight_stored'], o['nn_cosine_to_ucf']
    print('\n| 비교군 | 영상 수 | frame AUC | frame AP | 이상 구간 중앙값 | 정상 구간 중앙값 | UCF 최근접 코사인 중앙값 |')
    print('| --- | --- | --- | --- | --- | --- | --- |')
    print(f"| UCF 테스트 | {u['videos']} | {fmt(u['frame_auc'])} | {fmt(u['frame_ap'])} | {fmt(u['median_score_anomaly'])} | "
          f"{fmt(u['median_score_normal'])} | {fmt(nn['ucf_baseline']['nn_cos_median'])} (기준선) |")
    print(f"| AI-Hub 싸움 (저장 특징) | {a['videos']} | {fmt(a['frame_auc'])} | {fmt(a['frame_ap'])} | "
          f"{fmt(a['median_score_anomaly'])} | {fmt(a['median_score_normal'])} | {fmt(nn['aihub_fight_stored']['nn_cos_median'])} |")
    for k, v in o.get('lab', {}).items():
        print(f"| 연구실 {k} (GT 없음) | 1 | - | - | 전체 중앙값 {fmt(v['median_score'])} | - | {fmt(nn['lab:' + k]['nn_cos_median'])} |")
    print('\n데모 후보:')
    for c in o['demo_candidates']:
        print(f"  {c['video']} ({c['split']}) AUC {c['frame_auc']:.3f} 이상 {c['median_score_anomaly']:.3f} / "
              f"정상 {c['median_score_normal']:.3f} event {c['event_frame']}")


# ---------------------------------------------------------------- stage 2
def stage2(args, device):
    from PIL import Image
    from scripts.domain_gap import load_ucf_bank, encode_video, l2n
    from scripts.prepare_cctv_dataset import decode_sampled_frames, encode_clip_features
    from utils.clip import clip

    model, vlen = load_model(args, device)
    clip_model, clip_pre = clip.load('ViT-B/16', device)
    clip_model.eval()
    bank = load_ucf_bank(args.ucf_test_list, args.ucf_gt)[0]
    entries = {stem_of(e['path']): e for e in load_manifest(args.manifest, 'Fight')}

    labels = {}
    if args.vl_zip:
        with zipfile.ZipFile(args.vl_zip) as z:
            for n in z.namelist():
                if n.lower().endswith('.json'):
                    labels[os.path.splitext(os.path.basename(n))[0]] = json.loads(z.read(n).decode('utf-8'))

    tmp = tempfile.mkdtemp(prefix='cross_domain_', dir=args.scratch_dir)
    rows = []
    with zipfile.ZipFile(args.vs_zip) as z:
        members = {os.path.splitext(os.path.basename(n))[0]: n for n in z.namelist() if n.lower().endswith('.mp4')}
        for stem in args.reencode:
            if stem not in members or stem not in entries:
                print(f'[건너뜀] {stem}: zip 또는 manifest에 없음')
                continue
            e = entries[stem]
            ev = e['event_frame']
            if stem in labels:
                lev = labels[stem]['annotations'].get('event_frame', [])
                if lev != ev:
                    print(f'  [주의] {stem}: VL 라벨 event_frame {lev} != manifest {ev}; VL 라벨 사용')
                ev = lev
            vp = os.path.join(tmp, f'{stem}.mp4')
            with open(vp, 'wb') as fp:
                fp.write(z.read(members[stem]))
            stored = np.load(e['path']).astype(np.float32)
            n = len(stored)
            frames, _, _ = decode_sampled_frames(vp, 0)
            repro = encode_clip_features(frames, clip_model, clip_pre, device, 64).astype(np.float32)[:n]
            ucfway = encode_video(clip_model, vp, '256_center', 0, device)[:n]
            os.remove(vp)
            g = gt_from_events(n, ev)
            for name, f in (('stored (CLIP 224 center, offset 8)', stored),
                            ('re-encoded same as stored', repro),
                            ('re-encoded UCF way (256_center, offset 0)', ucfway)):
                m = min(len(f), n)
                sc = score_features(model, f[:m], vlen, device)
                met = frame_metrics(sc, g[:m * STRIDE])
                nnm, _ = nn_summary(f[:m], bank, device)
                rows.append({'video': stem, 'features': name, 'snippets': m,
                             'cos_to_stored': float(np.median((l2n(f[:m]) * l2n(stored[:m])).sum(-1))),
                             **met, 'score_rise': (met['median_score_anomaly'] - met['median_score_normal'])
                             if met['median_score_normal'] is not None else None, **nnm})
    write_csv(os.path.join(args.out_dir, 'stage2_reencode.csv'), rows)
    with open(os.path.join(args.out_dir, 'stage2_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(rows, fp, ensure_ascii=False, indent=2)
    print('\n| 영상 | 특징 | 저장 특징과 코사인 | frame AUC | 이상 중앙값 | 정상 중앙값 | UCF 최근접 코사인 |')
    print('| --- | --- | --- | --- | --- | --- | --- |')
    for r in rows:
        print(f"| {r['video']} | {r['features']} | {fmt(r['cos_to_stored'])} | {fmt(r['frame_auc'])} | "
              f"{fmt(r['median_score_anomaly'])} | {fmt(r['median_score_normal'])} | {fmt(r['nn_cos_median'])} |")


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', type=int, choices=[1, 2], default=1)
    ap.add_argument('--checkpoint', default='save/ucf-2026-11-11-17-07-32-100326/model.pth')
    ap.add_argument('--personalization_type', default='low_rank', choices=['none', 'low_rank', 'full_rank'])
    ap.add_argument('--personalized_rank', type=int, default=4)
    ap.add_argument('--ucf_test_list', default='data/list/ucf_test.csv')
    ap.add_argument('--ucf_gt', default='data/gt_ucf.npy')
    ap.add_argument('--manifest', default='data/list/cctv_manifest.jsonl')
    ap.add_argument('--lab_videos', nargs='*', default=['artifacts/raw_assault.mp4'])
    ap.add_argument('--baseline_videos', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--vs_zip', help='2단계: AI-Hub VS_싸움.zip')
    ap.add_argument('--vl_zip', help='2단계: AI-Hub VL_싸움.zip (없으면 manifest의 event_frame 사용)')
    ap.add_argument('--reencode', nargs='*', default=['E03_029', 'E03_030'], help='2단계: 다시 인코딩할 영상 이름')
    ap.add_argument('--scratch_dir', default=None, help='2단계: 영상 임시 압축 해제 위치')
    ap.add_argument('--out_dir', default='artifacts/cross_domain_eval')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.stage == 1:
        stage1(args, device)
    else:
        if not args.vs_zip:
            raise SystemExit('--stage 2 에는 --vs_zip 이 필요합니다')
        stage2(args, device)


if __name__ == '__main__':
    main()
