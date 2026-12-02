"""연구실(현장) 영상과 UCF-Crime 영상의 CLIP 특징 거리(도메인 차이) 측정.

모델 입력과 같은 CLIP ViT-B/16 특징 공간에서
  1) 최근접 유사도: 각 스니펫이 UCF 특징 은행에서 가장 비슷한 스니펫과 얼마나 닮았나 (코사인)
     - 기준선: UCF 영상끼리 (자기 영상은 제외하고 찾음)
     - 비교:  현장 영상 → UCF
  2) 가장 닮은 UCF 영상 Top-5 (현장 영상이 어떤 UCF 장면과 가까운지)
  3) UCF 정상/이상 스니펫 중 어느 쪽에 더 가까운지
  4) 중심 거리: UCF 전체 평균 특징과 각 그룹 평균 특징의 코사인 유사도
  5) CLIP 제로샷 설명: '저화질 CCTV', '깨끗한 사무실 사진' 등 문장 중 어느 쪽에 가까운지
  6) PCA 2차원 산점도
를 계산한다. 현장 영상 특징은 저장된 UCF 특징과 같은 방식(기본: 256 축소 후 가운데 224, 16프레임 창의 첫 프레임)으로 만든다.
--ucf_videos 로 UCF 원본 mp4를 주면 같은 방식으로 다시 계산해 '저장 특징과의 일치도'(파이프라인 검증)도 함께 본다.

사용 예 (저장소 루트, GPU 권장):
    python scripts/domain_gap.py --videos artifacts/raw_assault.mp4 --ucf_videos ~/ucf_videos/Assault010_x264.mp4
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np

STRIDE = 16
PROBES = [
    'a low-quality black and white CCTV surveillance footage',
    'a grainy security camera video at night',
    'a blurry surveillance camera view of a street',
    'a surveillance camera view inside a store',
    'a clean high-resolution photo of an office',
    'a photo of a meeting room with a large table',
    'people fighting',
    'a person being assaulted',
]
# 차트 색 (dataviz 기본 팔레트, validate_palette.js 통과): 현장=blue, UCF 이상=orange, UCF 재인코딩=aqua, UCF 정상=중립 회색
C_LAB, C_UCF_ANO, C_UCF_RAW, C_UCF_NORM = '#257de0', '#f47230', '#00b894', '#9c9c9c'
TEXT, TEXT2 = '#191919', '#666666'


def video_name(path):
    import re
    return re.sub(r'__\d+$', '', os.path.splitext(os.path.basename(str(path)))[0])


def load_ucf_bank(test_list, gt_path):
    import pandas as pd
    df = pd.read_csv(test_list)
    gt = np.load(gt_path)
    feats, vid, lab, names, labels, off = [], [], [], [], [], 0
    for i, row in df.iterrows():
        f = np.load(row['path']).astype(np.float32)
        T = len(f)
        g = gt[off: off + T * STRIDE]
        off += T * STRIDE
        snip_lab = np.array([g[t * STRIDE: (t + 1) * STRIDE].max() if t * STRIDE < len(g) else 0 for t in range(T)])
        feats.append(f)
        vid.append(np.full(T, i))
        lab.append(snip_lab)
        names.append(video_name(row['path']))
        labels.append(str(row['label']))
    return np.concatenate(feats), np.concatenate(vid), np.concatenate(lab).astype(bool), names, labels


def encode_video(clip_model, path, crop, offset, device, batch=64):
    import cv2
    import torch
    from scripts.gradcam import CROPS, preprocess
    crop = {c[0]: c for c in CROPS}[crop]
    cap = cv2.VideoCapture(os.path.expanduser(path))
    if not cap.isOpened():
        raise SystemExit(f'영상을 열 수 없습니다: {path}')
    xs, out, i = [], [], 0
    dtype = clip_model.visual.conv1.weight.dtype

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
            xs.append(preprocess(f, crop)[0])
            if len(xs) >= batch:
                flush()
        i += 1
    flush()
    cap.release()
    return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def nn_cos(query, bank, bank_vid=None, exclude_vid=None, device='cpu', chunk=2048):
    """query 각 행의 bank 최근접 코사인과 그 인덱스. exclude_vid 와 같은 영상은 후보에서 제외."""
    import torch
    q = torch.from_numpy(l2n(query)).to(device)
    b = torch.from_numpy(l2n(bank)).to(device)
    mask = None
    if exclude_vid is not None:
        mask = torch.from_numpy(bank_vid == exclude_vid).to(device)
    best, idx = [], []
    for s in range(0, len(q), chunk):
        sim = q[s:s + chunk] @ b.T
        if mask is not None:
            sim[:, mask] = -2
        v, j = sim.max(dim=1)
        best.append(v.cpu().numpy())
        idx.append(j.cpu().numpy())
    return np.concatenate(best), np.concatenate(idx)


def main():
    import torch
    from utils.clip import clip

    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', nargs='+', required=True, help='현장(연구실) 원본 영상들 (--save_raw 로 찍은 것)')
    ap.add_argument('--ucf_videos', nargs='*', default=[], help='비교용 UCF 원본 mp4 (선택)')
    ap.add_argument('--test_list', default='data/list/ucf_test.csv')
    ap.add_argument('--gt', default='data/gt_ucf.npy')
    ap.add_argument('--crop', default='256_center')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--baseline_videos', type=int, default=60, help='기준선 계산에 쓸 UCF 영상 수 (무작위)')
    ap.add_argument('--out_dir', default='artifacts/domain_gap')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print('UCF 특징 은행 불러오는 중...')
    bank, bank_vid, bank_ano, names, vlabels = load_ucf_bank(args.test_list, args.gt)
    print(f'  UCF 테스트 영상 {len(names)}개, 스니펫 {len(bank)}개 (이상 스니펫 {bank_ano.sum()}개)')

    print(f'CLIP ViT-B/16 로드 (device={device})...')
    clip_model, _ = clip.load('ViT-B/16', device)
    clip_model.eval()

    groups = {}   # 이름 -> (특징, 종류)
    for p in args.videos:
        groups[f'lab: {os.path.basename(p)}'] = (encode_video(clip_model, p, args.crop, args.offset, device), 'lab')
    for p in args.ucf_videos:
        groups[f'UCF re-encoded: {os.path.basename(p)}'] = (encode_video(clip_model, p, args.crop, args.offset, device), 'ucf_raw')

    # --- 기준선: UCF 영상끼리 (자기 영상 제외)
    base_ids = rng.choice(len(names), size=min(args.baseline_videos, len(names)), replace=False)
    base_sims = []
    for v in base_ids:
        q = bank[bank_vid == v]
        s, _ = nn_cos(q, bank, bank_vid, v, device)
        base_sims.append(s)
    base_sims = np.concatenate(base_sims)

    mu_ucf = l2n(bank.mean(0))
    summary = {'crop': args.crop, 'offset': args.offset,
               'ucf_bank': {'videos': len(names), 'snippets': int(len(bank))},
               'baseline_ucf_to_ucf': {'nn_cos_median': float(np.median(base_sims)),
                                       'nn_cos_p10': float(np.percentile(base_sims, 10)),
                                       'nn_cos_p90': float(np.percentile(base_sims, 90)),
                                       'videos_used': int(len(base_ids))},
               'groups': {}}
    print(f"\n[기준선] UCF→UCF 최근접 코사인 중앙값 {summary['baseline_ucf_to_ucf']['nn_cos_median']:.3f} "
          f"(10~90%: {summary['baseline_ucf_to_ucf']['nn_cos_p10']:.3f}~{summary['baseline_ucf_to_ucf']['nn_cos_p90']:.3f})")

    group_sims = {}
    for gname, (f, kind) in groups.items():
        if len(f) == 0:
            print(f'[건너뜀] {gname}: 프레임 없음')
            continue
        exclude = None
        if kind == 'ucf_raw':   # 같은 UCF 영상이 은행에 있으면 제외하고 찾음 (공정한 비교)
            n = video_name(gname.split(': ')[1])
            exclude = names.index(n) if n in names else None
        s, j = nn_cos(f, bank, bank_vid, exclude, device)
        group_sims[gname] = s
        # 가장 닮은 UCF 영상 Top-5 (최근접 스니펫이 속한 영상 빈도)
        vids, counts = np.unique(bank_vid[j], return_counts=True)
        order = np.argsort(-counts)[:5]
        top5 = [{'video': names[vids[k]], 'label': vlabels[vids[k]], 'share': round(float(counts[k] / len(j)), 3)}
                for k in order]
        s_norm, _ = nn_cos(f, bank[~bank_ano], bank_vid[~bank_ano], exclude, device)
        s_ano, _ = nn_cos(f, bank[bank_ano], bank_vid[bank_ano], exclude, device)
        entry = {'snippets': int(len(f)),
                 'nn_cos_median': float(np.median(s)), 'nn_cos_p10': float(np.percentile(s, 10)),
                 'nn_cos_p90': float(np.percentile(s, 90)),
                 'share_below_baseline_p10': float((s < summary['baseline_ucf_to_ucf']['nn_cos_p10']).mean()),
                 'centroid_cos_to_ucf': float(l2n(f.mean(0)) @ mu_ucf),
                 'closer_to': 'UCF normal' if np.median(s_norm) >= np.median(s_ano) else 'UCF anomaly',
                 'nn_cos_median_to_ucf_normal': float(np.median(s_norm)),
                 'nn_cos_median_to_ucf_anomaly': float(np.median(s_ano)),
                 'top5_similar_ucf_videos': top5}
        if kind == 'ucf_raw':
            n = video_name(gname.split(': ')[1])
            if n in names:   # 저장된 특징과 직접 비교 (같은 위치 스니펫)
                stored = bank[bank_vid == names.index(n)]
                m = min(len(stored), len(f))
                entry['cos_to_own_stored_features'] = float(np.median((l2n(stored[:m]) * l2n(f[:m])).sum(-1)))
        summary['groups'][gname] = entry
        print(f"[{gname}] 스니펫 {len(f)}개 | 최근접 코사인 중앙값 {entry['nn_cos_median']:.3f} | "
              f"기준선 하위 10%보다 낮은 비율 {entry['share_below_baseline_p10']:.0%} | 더 가까운 쪽: {entry['closer_to']}")
        print('   가장 닮은 UCF 영상: ' + ', '.join(f"{t['video']}({t['share']:.0%})" for t in top5))
        if 'cos_to_own_stored_features' in entry:
            print(f"   저장된 자기 특징과의 코사인 {entry['cos_to_own_stored_features']:.3f} (파이프라인 검증)")

    # --- CLIP 제로샷 설명
    with torch.no_grad():
        tok = clip.tokenize(PROBES).to(device)
        tf = l2n(clip_model.encode_text_original(tok).float().cpu().numpy())

    def probe(f):
        logits = 100 * l2n(f) @ tf.T
        p = np.exp(logits - logits.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)).mean(0)

    sample = bank[rng.choice(len(bank), size=min(20000, len(bank)), replace=False)]
    probe_rows = {'UCF test (all)': probe(sample)}
    for gname, (f, _) in groups.items():
        if len(f):
            probe_rows[gname] = probe(f)
    summary['zero_shot_probes'] = {g: {PROBES[k]: round(float(v[k]), 4) for k in range(len(PROBES))}
                                   for g, v in probe_rows.items()}

    with open(os.path.join(args.out_dir, 'summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    try:
        import matplotlib  # noqa: F401
        plot_all(args.out_dir, base_sims, group_sims, groups, bank, bank_ano, rng, probe_rows, summary)
        print(f'\n결과: {args.out_dir}/ (summary.json, nn_cosine.png, pca.png, zero_shot.png)')
    except ImportError:
        print(f'\n결과: {args.out_dir}/summary.json  (그래프는 matplotlib 설치 후: pip install matplotlib)')


# ----------------------------------------------------------------------------
def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#cccccc')
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis='y', color='#eeeeee', lw=0.8)
    ax.set_axisbelow(True)


def plot_all(out_dir, base_sims, group_sims, groups, bank, bank_ano, rng, probe_rows, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # 1) 최근접 코사인 분포 (가로 박스: 그룹당 한 줄)
    rows = [('UCF -> UCF (baseline)', base_sims, C_UCF_NORM)]
    for g, s in group_sims.items():
        rows.append((g, s, C_LAB if groups[g][1] == 'lab' else C_UCF_RAW))
    fig, ax = plt.subplots(figsize=(9, 1.0 + 0.7 * len(rows)))
    for k, (label, s, c) in enumerate(rows[::-1]):
        ax.boxplot([s], positions=[k], vert=False, widths=0.45, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=c, edgecolor=c, alpha=0.35), medianprops=dict(color=c, lw=2),
                   whiskerprops=dict(color=c), capprops=dict(color=c))
        ax.text(np.median(s), k + 0.32, f'{np.median(s):.3f}', ha='center', va='bottom', fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9, color=TEXT)
    ax.set_xlabel('nearest-neighbour cosine to the UCF feature bank (higher = more UCF-like)', color=TEXT2, fontsize=9)
    ax.set_title('CLIP feature distance: field video vs UCF-Crime', loc='left', color=TEXT, fontsize=11)
    _style(ax)
    ax.grid(axis='x', color='#eeeeee', lw=0.8)
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'nn_cosine.png'), dpi=150)
    plt.close(fig)

    # 2) PCA 산점도
    from sklearn.decomposition import PCA
    idx = rng.choice(len(bank), size=min(8000, len(bank)), replace=False)
    allf = [l2n(bank[idx])] + [l2n(f) for f, _ in groups.values() if len(f)]
    pca = PCA(n_components=2, random_state=0).fit(np.concatenate(allf))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ub = pca.transform(l2n(bank[idx]))
    an = bank_ano[idx]
    ax.scatter(ub[~an, 0], ub[~an, 1], s=4, c=C_UCF_NORM, alpha=0.35, lw=0, label='UCF normal snippets')
    ax.scatter(ub[an, 0], ub[an, 1], s=4, c=C_UCF_ANO, alpha=0.5, lw=0, label='UCF anomalous snippets')
    for g, (f, kind) in groups.items():
        if len(f):
            p = pca.transform(l2n(f))
            ax.scatter(p[:, 0], p[:, 1], s=14, c=C_LAB if kind == 'lab' else C_UCF_RAW,
                       marker='o' if kind == 'lab' else '^', edgecolors='white', linewidths=0.6, label=g)
    ax.set_xlabel('PC1', color=TEXT2)
    ax.set_ylabel('PC2', color=TEXT2)
    ax.set_title('CLIP feature PCA (one dot = one 16-frame snippet)', loc='left', color=TEXT, fontsize=11)
    ax.legend(fontsize=8, frameon=False, markerscale=2, loc='best')
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'pca.png'), dpi=150)
    plt.close(fig)

    # 3) 제로샷 설명 (그룹별 가로 막대)
    gnames = list(probe_rows.keys())
    colors = [C_UCF_NORM] + [C_LAB if groups[g][1] == 'lab' else C_UCF_RAW for g in gnames[1:]]
    y = np.arange(len(PROBES))
    h = 0.8 / len(gnames)
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.55 * len(PROBES)))
    for k, (g, c) in enumerate(zip(gnames, colors)):
        ax.barh(y + (k - (len(gnames) - 1) / 2) * h, probe_rows[g], height=h * 0.85, color=c, label=g)
    ax.set_yticks(y)
    ax.set_yticklabels(PROBES, fontsize=8.5, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel('CLIP zero-shot probability (mean over snippets)', color=TEXT2, fontsize=9)
    ax.set_title('What does CLIP think these videos look like?', loc='left', color=TEXT, fontsize=11, pad=24)
    ax.legend(fontsize=8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.02), ncol=len(gnames))
    _style(ax)
    ax.grid(axis='x', color='#eeeeee', lw=0.8)
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'zero_shot.png'), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()