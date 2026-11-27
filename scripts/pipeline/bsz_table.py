# -*- coding: utf-8 -*-
r"""
bsz_table.py —— (2026-10-21 组会后) 每批飞机数敏感性, 用主配置 IL+N+O+DP10, 按密度, 加运行时间(只读)
    python scripts/pipeline/bsz_table.py --cells 2884_0.8,...,3400_1.3 [--prefix smoke_]

数据 = run_exp3.sh 第 1 段的计时重跑(同一台机器, 最多 8 个任务同时跑, λ=0.5, 每批 5/10/15/20 架, 全部 2,201 架):
  runs/exp3_bsz_tm/R3cNS_n{n}_{格}.json(IL+N+O, 带每批用时) 和 R3cNS_n{n}_dp10_{格}.json(+DP10)
成本差对 NAMOA*-2(逐架 FCFS, 不受分组影响), 批 bootstrap 和置换检验都按原来每批 10 架分组(同 exp2 第 D 段), p 不校正。
运行时间: 秒/架 = (IL+N+O 用时 + DP10 用时) / 架数; 每批 = IL+N+O 部分每批用时的 中位 / 最慢(DP 是整段第二遍, 没有每批时间)。
回归: 重跑的 IL+N+O 必须与原结果逐架相同(n=10 对 fgrt_full_ord/R3cNS_w500, 其余对 exp2_bsz)。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp2_table as E2                                # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)

W5 = E2.W5
DENS = (('0.8', '0.8x'), ('1', '1.0x'), ('1.3', '1.3x'), ('all', '三个密度合计'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--sizes', default='5,10,15,20')
    ap.add_argument('--w', type=int, default=500, help='权重(千分), 正式 500')
    a = ap.parse_args()
    P = a.prefix
    cells_all = [tuple(c.split('_')) for c in a.cells.split(',')]
    sizes = [int(x) for x in a.sizes.split(',')]
    V = a.w
    TM = f'runs/{P}exp3_bsz_tm'
    print(f'=== 每批飞机数(λ={V / 1000:.1f}, IL+N+O+DP10) vs NAMOA*-2: 成本差 %, 95% CI, p(未校正); 运行时间 秒/架, 每批 中位/最慢(秒) ===')
    for fac, lab in DENS:
        cells = [(b, f) for (b, f) in cells_all if fac == 'all' or f == fac]
        if not cells:
            continue
        bms = E2.bms_of(cells)
        ref = E2.ref_of(P, V, cells)
        print(f'\n--- 密度 {lab} ---')
        print(f'    {"每批":>4}{"成本差%":>9}{"95% CI":>18}{"p":>7}{"秒/架":>8}{"每批中位":>9}{"最慢":>7}{"不加DP 成本差%":>16}   回归')
        for n in sizes:
            d0, _c, (ok0, tot0), _w, n0 = E2.gather(f'{TM}/R3cNS_n{n}_{{b}}_{{f}}.json', cells, 'ours')
            d1, _c1, _ok1, _w1, n1 = E2.gather(f'{TM}/R3cNS_n{n}_dp10_{{b}}_{{f}}.json', cells, 'ours')
            if not d1 or n1 < len(cells):
                print(f'    {n:>4}  缺(+DP10 只有 {n1}/{len(cells)} 格)')
                continue
            r = W5.compare(ref, d1, V / 1000.0, bms)
            r0 = W5.compare(ref, d0, V / 1000.0, bms) if d0 else None
            secs, n_ac, per_b = 0.0, 0, []
            for (b, f) in cells:
                p1 = f'{TM}/R3cNS_n{n}_dp10_{b}_{f}.json'
                p0 = f'{TM}/R3cNS_n{n}_{b}_{f}.json'
                dd = json.load(open(p1, encoding='utf-8'))
                secs += float(dd.get('wall', 0.0))
                n_ac += len(dd['aircraft'])
                if os.path.exists(p0):
                    per_b += [float(x['sec']) for x in json.load(open(p0, encoding='utf-8')).get('batches', [])
                              if isinstance(x, dict) and 'sec' in x]
            old = (f'runs/{P}fgrt_full_ord/R3cNS_{E2.TG(V)}_{{b}}_{{f}}.json' if n == 10
                   else f'runs/{P}exp2_bsz/R3cNS_n{n}_{{b}}_{{f}}.json')
            dold, *_x = E2.gather(old, cells, 'ours')
            ks = set(dold) & set(d0)
            same = sum(1 for k in ks if abs(dold[k][0] - d0[k][0]) < 1e-6 and abs(dold[k][1] - d0[k][1]) < 1e-6)
            pb = f'{np.median(per_b):>9.1f}{max(per_b):>7.1f}' if per_b else f'{"—":>9}{"—":>7}'
            ci = '[{:+.2f},{:+.2f}]'.format(r['ci'][0], r['ci'][1])
            nodp = '{:+.2f}'.format(r0['tot']) if r0 else '缺'
            print(f'    {n:>4}{r["tot"]:>+9.2f}{ci:>18}{r["p_perm"]:>7.2f}'
                  f'{secs / max(n_ac, 1):>8.2f}{pb}{nodp:>16}   {same}/{len(ks)} 逐架相同')


if __name__ == '__main__':
    main()
