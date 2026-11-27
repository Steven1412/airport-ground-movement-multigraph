# -*- coding: utf-8 -*-
r"""
lam1_quant.py —— (2026-10-21 组会后) "λ=1 为什么更差" 的定量拆分(只读, 不改任何已有文件)
    python scripts/pipeline/lam1_quant.py --cells 2884_0.8,...,3400_1.3 [--prefix smoke_] [--ws 0,500,1000]

按 参考实现的记账(marl_t8.py 第 44–46 行的常数, 已在 marl_t8 自检里与计费逐架对上):
  一次停车(机位或节点) = 停车秒数 W 计入时间、怠速油 IDLE[机型]·W 计入油, 外加一次起步惩罚(时间 BT[机型]、油 BF[机型])
  -> 等待成本 C_wait = λ·(W + n·BT) + (1−λ)·(IDLE·W + n·BF);  行驶成本 C_move = 总成本 − C_wait
对每架飞机算 IL(只用路由器)和 IL+N+O+DP10 相对 NAMOA*-2 的差, 按 离场/到达 × 同路线/异路线 分组,
把成本差拆成 "多等的" 和 "开得不一样的" 两块(都占 NAMOA*-2 总成本的 %), 外加每架多等的秒数和多停的次数。
自检: 对计费完整的方法(NAMOA*-2、+DP10), 计费时间 T 应 ≈ 实际用时(最后离开 − 实际出发) + n·BT; 打印残差。
  IL / IL+N+O 的"节点回退等待"只计时间、不计怠速油和起步惩罚(论文 4.2 节), 所以 IL 的残差会偏负, 拆分里 IL 的等待块略偏大。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import acct_table as A                                 # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)
import exp2_table as E2                                # noqa: E402
import stgt_rl_eval as S                               # noqa: E402
from marl_t8 import IDLE_FUEL, BREAKAWAY_FUEL, BREAKAWAY_TIME   # noqa: E402
from segment_model import SegmentModel                 # noqa: E402

W5 = E2.W5
TG = E2.TG
DENS = (('0.8', '0.8x'), ('1', '1.0x'), ('1.3', '1.3x'), ('all', '合计'))
GROUPS = (('dep', True, '离场·同路线'), ('dep', False, '离场·异路线'), ('arr', True, '到达·同路线'), ('arr', False, '到达·异路线'))


def wclass(sm, b, f):
    D = S.load_setup(sm, None, 'final', scenario=E2.T8.scen_path(b, f), mask_dir='')
    return {str(a['id']): a['weight_class'] for bt in D['batches'] for a in bt}


def decomp(rec, sched, wc, lam):
    """-> (总成本, 等待成本, 等待秒, 停车次数, 自检残差 T − 实际用时)
    本地核对: 计费时间 T 恰好等于实际用时(最后离开 − 实际出发), 起步惩罚的时间体现在重新起步那段边走得更慢,
    已含在实际用时里。所以等待块的时间 = 停车秒数 W + 停车次数 × BT(从行驶时间里划过来), 行驶块 = 其余。"""
    T, F, itv, _se, _r = rec
    U, stand, node, n, _e = A.per_ac(rec, sched)
    W = stand + node
    start = rec[3] if rec[3] is not None else sched + max(U, 0.0)
    elapsed = max(b for _a, b in itv) - start
    c_tot = lam * T + (1 - lam) * F
    c_wait = lam * (W + n * BREAKAWAY_TIME[wc]) + (1 - lam) * (IDLE_FUEL[wc] * W + n * BREAKAWAY_FUEL[wc])
    return c_tot, c_wait, W, n, T - elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--ws', default='0,500,1000')
    a = ap.parse_args()
    P = a.prefix
    cells_all = [tuple(c.split('_')) for c in a.cells.split(',')]
    sm = SegmentModel().enable_fast()
    info = {c: A.scen_info(*c) for c in cells_all}
    wcs = {c: wclass(sm, *c) for c in cells_all}
    print('=== λ=1 为什么更差: 成本差拆成 "多等的" + "开得不一样的"(都占 NAMOA*-2 总成本 %); 等待 = 机位 + 节点, 含怠速油和起步惩罚 ===')
    print('    每组: 差%(等待块%/行驶块%) 每架多等秒数/每架多收惩罚次数(我们 − NAMOA*-2); λ=1 时拆分严格等于账面')
    resid = {}
    for v in [int(x) for x in a.ws.split(',')]:
        lam, T = v / 1000.0, TG(v)
        print(f'\n--- λ={lam:.1f} ---')
        hdr = ''.join(f'{lab:>36}' for _k, _s, lab in GROUPS)
        print(f'    {"方法":13}{"密度":>5}{"总差% (等待/行驶)":>24}{hdr}')
        for nm, pat in (('IL', 'R3_{T}'), ('IL+N+O+DP10', 'R3cNS_{T}_dp10')):
            for fac, lab in DENS:
                cells = [c for c in cells_all if fac == 'all' or c[1] == fac]
                ref_tot = 0.0
                tot = np.zeros(2)
                g = {k: [np.zeros(2), 0.0, 0.0, 0] for k in GROUPS}    # [差(等待, 行驶)], 多等秒, 多停次数, 架数
                for c in cells:
                    inf, t0 = info[c]
                    O = A.recs_ours(f'runs/{P}fgrt_full_ord/{pat.format(T=T)}_{c[0]}_{c[1]}.json', t0)
                    R = A.recs_namoa(W5.ref_dir(P, v, c[0], c[1]))
                    if not O or not R:
                        continue
                    for i in set(O) & set(R) & set(inf) & set(wcs[c]):
                        wc = wcs[c][i]
                        if wc not in IDLE_FUEL:
                            continue
                        co, wo, Wo, no, ro = decomp(O[i], inf[i][1], wc, lam)
                        cr, wr, Wr, nr, rr = decomp(R[i], inf[i][1], wc, lam)
                        ref_tot += cr
                        d = np.array([wo - wr, (co - wo) - (cr - wr)])
                        tot += d
                        key = ('dep' if inf[i][0].startswith('dep') else 'arr', O[i][4] == R[i][4])
                        gk = next(k for k in GROUPS if k[:2] == key)
                        g[gk][0] += d
                        g[gk][1] += Wo - Wr
                        g[gk][2] += no - nr
                        g[gk][3] += 1
                        if fac == 'all':
                            resid.setdefault((nm, v), []).append((ro, no))
                            if nm == 'IL':
                                resid.setdefault(('NAMOA*-2', v), []).append((rr, nr))
                if ref_tot <= 0:
                    print(f'    {nm:13}{lab:>5}  缺')
                    continue
                pc = lambda x: 100.0 * x / ref_tot                        # noqa: E731
                line = f'    {nm:13}{lab:>5}{f"{pc(tot.sum()):+.2f} ({pc(tot[0]):+.2f}/{pc(tot[1]):+.2f})":>24}'
                for k in GROUPS:
                    dd, w_s, n_s, n_ac = g[k]
                    if not n_ac:
                        line += f'{"—":>36}'
                        continue
                    cell = f'{pc(dd.sum()):+.2f}({pc(dd[0]):+.2f}/{pc(dd[1]):+.2f}) {w_s / n_ac:+.1f}s/{n_s / n_ac:+.2f}'
                    line += f'{cell:>36}'
                print(line)
    print('\n=== 自检(合计所有密度): 计费时间 − 实际用时, 应 ≈ 0(说明时间账完全由记录的区间解释); 以及每架平均停车次数 ===')
    print('    IL / IL+N+O 的节点回退等待只计时间、不收起步惩罚和怠速油, 所以 IL 的等待块会略偏大(每次回退等待约多算 BT 和 BF)')
    for (nm, v), r in sorted(resid.items(), key=lambda x: (x[0][1], x[0][0])):
        rr = np.array([x[0] for x in r])
        print(f'    λ={v / 1000:.1f} {nm:13} 残差 中位 {np.median(rr):+6.2f} s, |残差|>0.5 s 的比例 {100.0 * np.mean(np.abs(rr) > 0.5):5.1f}%'
              f'   每架停车 {np.mean([x[1] for x in r]):.3f} 次  ({len(r)} 架)')


if __name__ == '__main__':
    main()
