"""live_demo.py 판정 기록(csv)의 점수를 로그 눈금으로 그리고, 평상시 구간과 이상 행동 구간을 비교한다.

점수가 0.0000처럼 아주 작아도, 로그 눈금에서는 1e-6 → 1e-4 같은 '100배 상승'이 보인다.
그런 일관된 차이가 있으면 '평상시 대비 몇 배' 방식의 현장 맞춤 기준값을 정할 수 있다.

사용 예:
    python scripts/score_timeline.py artifacts/judged_assault_log.csv --normal 3-30 --event 30-75 --event 105-135
    (구간은 초 단위, 녹화 시작 기준. 처음 2~3초는 모델이 볼 장면이 적어 불안정하므로 빼는 게 좋음)
"""
import argparse
import os

import numpy as np


def parse_ranges(items):
    out = []
    for it in items or []:
        a, b = it.split('-')
        out.append((float(a), float(b)))
    return out


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--normal', nargs='*', default=[], help='평상시 구간(초) 예: 3-30')
    ap.add_argument('--event', nargs='*', default=[], help='이상 행동 구간(초) 예: 30-75')
    ap.add_argument('--skip', type=float, default=3.0, help='시작 후 무시할 초 (기본 3초)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    d = pd.read_csv(args.log)
    t = d['frame'].to_numpy() / args.fps
    s = np.clip(d['score'].astype(float).to_numpy(), 1e-12, 1)
    keep = t >= args.skip
    t, s = t[keep], s[keep]
    ls = np.log10(s)
    print(f'판정 {len(s)}개 ({t.min():.1f}~{t.max():.1f}초), 점수 범위 {s.min():.2e} ~ {s.max():.2e}')
    if s.max() < 1e-11:
        print('[주의] 점수가 모두 1e-12 이하입니다. 기록 정밀도가 낮은 예전 로그일 수 있어요 (소수점 4자리 → 전부 0).')

    def seg_mask(ranges):
        m = np.zeros_like(t, bool)
        for a, b in ranges:
            m |= (t >= a) & (t < b)
        return m

    nr, er = parse_ranges(args.normal), parse_ranges(args.event)
    if nr and er:
        mn, me = seg_mask(nr), seg_mask(er)
        if mn.any() and me.any():
            gn, ge = np.median(ls[mn]), np.median(ls[me])
            hi_n = np.percentile(ls[mn], 95)
            print(f'평상시 중앙값 {10 ** gn:.2e}  |  이상 행동 중앙값 {10 ** ge:.2e}  |  배율 {10 ** (ge - gn):.1f}배')
            print(f'평상시 상위 5% 값 {10 ** hi_n:.2e} 보다 높은 이상 행동 판정 비율: {(ls[me] > hi_n).mean():.0%}')
            try:
                from sklearn.metrics import roc_auc_score
                y = np.r_[np.zeros(mn.sum()), np.ones(me.sum())]
                auc = roc_auc_score(y, np.r_[ls[mn], ls[me]])
                print(f'평상시 vs 이상 행동 구분력(AUC): {auc:.3f}  (0.5=구분 못함, 1.0=완벽)')
            except ImportError:
                pass

    out = args.out or os.path.splitext(args.log)[0] + '_timeline.png'
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('그래프는 matplotlib 설치 후 그려집니다: pip install matplotlib')
        return
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for a, b in er:
        ax.axvspan(a, b, color='#f47230', alpha=0.15, lw=0)
    for a, b in nr:
        ax.axvspan(a, b, color='#9c9c9c', alpha=0.12, lw=0)
    ax.plot(t, s, color='#257de0', lw=1.6)
    ax.set_yscale('log')
    ax.set_xlabel('seconds', color='#666666')
    ax.set_ylabel('anomaly score (log)', color='#666666')
    ax.set_title(os.path.basename(args.log) + '   (orange = event, gray = normal)', loc='left', fontsize=10,
                 color='#191919')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis='y', color='#eeeeee')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f'그래프: {out}')


if __name__ == '__main__':
    main()