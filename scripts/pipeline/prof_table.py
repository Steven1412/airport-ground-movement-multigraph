# -*- coding: utf-8 -*-
r"""
prof_table.py —— (2026-11-04 导师问"剖面多了是否更有效") 剖面数之间的直接配对比较(只读, 不重跑)
    python scripts/pipeline/prof_table.py --cells 2884_0.8,...,3400_1.3 [--prefix smoke_]

主表(t3_table)里每一行都只和 NAMOA*-2 比; 这里让剖面数不同的两档【直接】配对:
  网络搜索:  NAMOA*-1 -> NAMOA*-2           (u=1 -> u=2)
  我们的 DP: DP1 -> DP2 / DP2 -> DP10 / DP1 -> DP10 / DP10 -> DP20(全部剖面)
数据、读法、检验和主表完全一样(t3_table.arms 的路径 + wang5_table.compare):
  差值 % = (后者总成本 - 前者总成本) / 前者总成本, 负 = 剖面多的那档更便宜;
  * = 逐批配对置换检验 p<0.05, 同一比较 3 个权重 Holm; CI = 场景内按批 bootstrap 95%。
另列: 更便宜 / 相同 / 更贵 的批数, 以及成本有变化的飞机数(两档逐架加权成本不同)。
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t3_table as T3                                  # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)

E2, W5 = T3.E2, T3.W5

PAIRS = [  # (标题, 前者 = 剖面少, 后者 = 剖面多)
    ('网络搜索 u=1 -> u=2 (NAMOA*-1 -> NAMOA*-2)', 'NAMOA*-1', 'NAMOA*-2 (ref)'),
    ('DP1 -> DP2', 'IL+N+O+DP1', 'IL+N+O+DP2'),
    ('DP2 -> DP10', 'IL+N+O+DP2', 'IL+N+O+DP10'),
    ('DP1 -> DP10', 'IL+N+O+DP1', 'IL+N+O+DP10'),
    ('DP10 -> DP20(全部剖面)', 'IL+N+O+DP10', 'IL+N+O+DP20'),
    ('[核对] NAMOA*-2 -> DP10(必须等于主表 exp3_TABLE 的 DP10 行)', 'NAMOA*-2 (ref)', 'IL+N+O+DP10'),
]


def load(P, v, cells, name):
    """-> {(b,f,id): (time, fuel)}(主表同一份数据)。"""
    if name == 'NAMOA*-2 (ref)':
        return E2.ref_of(P, v, cells)
    for nm, kind, pat, _tk, _tp in T3.arms(P, v, cells):
        if nm == name:
            return E2.gather(pat, cells, kind)[0]
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--ws3', default='0,500,1000')
    a = ap.parse_args()
    P = a.prefix
    cells_all = [tuple(c.split('_')) for c in a.cells.split(',')]
    ws = [int(x) for x in a.ws3.split(',')]
    names = sorted({n for _t, x, y in PAIRS for n in (x, y)})
    data = {(v, n): load(P, v, cells_all, n) for v in ws for n in names}
    print('=== 剖面数之间的直接配对比较: 差值 % = (剖面多 - 剖面少) / 剖面少, 负 = 剖面多更便宜 ===')
    print('    * = 逐批配对置换检验 p<0.05(同一比较 3 个权重 Holm); CI = 场景内按批 bootstrap 95%')
    print('    批: 更便宜/相同/更贵 的批数;  变化架 = 两档逐架加权成本不同的飞机数 / 共同飞机数')
    for fac, lab in T3.DENS:
        cells = [(b, f) for (b, f) in cells_all if fac == 'all' or f == fac]
        if not cells:
            continue
        keep = set(cells)
        bms = E2.bms_of(cells)
        print(f'\n######## 密度 {lab}({len(cells)} 格) ########')
        for title, lo, hi in PAIRS:
            res, nchg = {}, {}
            for v in ws:
                x = {k: t for k, t in data[(v, lo)].items() if (k[0], k[1]) in keep}
                y = {k: t for k, t in data[(v, hi)].items() if (k[0], k[1]) in keep}
                res[v] = W5.compare(x, y, v / 1000.0, bms) if (x and y) else None
                ks = set(x) & set(y)
                lam = v / 1000.0
                nchg[v] = (sum(1 for k in ks if abs((lam * x[k][0] + (1 - lam) * x[k][1])
                                                    - (lam * y[k][0] + (1 - lam) * y[k][1])) > W5.EPS), len(ks))
            adj = W5.holm({v: res[v]['p_perm'] for v in ws if res[v]})
            print(f'  {title}')
            for v in ws:
                r = res[v]
                if not r:
                    print(f'    λ={v / 1000:<4}  缺数据')
                    continue
                star = '*' if adj.get(v, 1.0) < 0.05 else ' '
                print(f'    λ={v / 1000:<4} {r["tot"]:+.3f}%{star}  CI [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}]'
                      f'  p={r["p_perm"]:.4f} Holm={adj.get(v, 1.0):.4f}'
                      f'  批 {r["lo"]}/{r["eq"]}/{r["hi"]}  变化架 {nchg[v][0]}/{nchg[v][1]}')


if __name__ == '__main__':
    main()
