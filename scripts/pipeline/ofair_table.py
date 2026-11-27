# -*- coding: utf-8 -*-
r"""
ofair_table.py —— (2026-10-21) 排序层公平对照, 出表(只读, 不改任何已有文件)
    python scripts/pipeline/ofair_table.py --cells 2884_0.8,...,3400_1.3 --ws3 0,500,1000

exp2 的"随机对调"每批用满 8 次评估, 学出来的排序层一轮没变便宜就停 -> 两边预算不同, 不能直接比。这里两组同条件对照:
  同停止规则: R3cNS(学出来)            vs  Rs1~3(随机 + --swap_rand_stop)
  同评估次数: Lc(学出来 + --swap_cont)  vs  Rc1~3(随机续抽; Rc1 = exp2_abl/RNOr)
每个都有 不加 / +DP10 两列; 另 Ld(新代码不给新开关重跑) 和 R3cNS 逐架比(默认行为不变)。
统计口径同 exp2_table.py: 以批为单位, 配对置换检验(总差), 场景内分层的批 bootstrap 95% CI; 这里的 p 未做多重校正。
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
TG = E2.TG
LS, LC = '学出来·一败就停', '学出来·用满8次'


def arms(P, T):
    OF, AB, FX = f'runs/{P}fgrt_full_ord', f'runs/{P}exp2_abl', f'runs/{P}ofair'
    a = [(LS, f'{OF}/R3cNS_{T}_{{b}}_{{f}}.json', f'{OF}/R3cNS_{T}_dp10_{{b}}_{{f}}.json')]
    a += [(f'随机·一败就停 #{k}', f'{FX}/Rs{k}_{T}_{{b}}_{{f}}.json', f'{FX}/Rs{k}_{T}_dp10_{{b}}_{{f}}.json') for k in (1, 2, 3)]
    a += [(LC, f'{FX}/Lc_{T}_{{b}}_{{f}}.json', f'{FX}/Lc_{T}_dp10_{{b}}_{{f}}.json')]
    a += [('随机·用满8次 #1', f'{AB}/RNOr_{T}_{{b}}_{{f}}.json', f'{FX}/Rc1_{T}_dp10_{{b}}_{{f}}.json')]
    a += [(f'随机·用满8次 #{k}', f'{FX}/Rc{k}_{T}_{{b}}_{{f}}.json', f'{FX}/Rc{k}_{T}_dp10_{{b}}_{{f}}.json') for k in (2, 3)]
    return a


def evals_of(pat, cells):
    """-> (平均每批评估次数(含 FCFS 那次和最后的整批重排), 动了顺序的批 %, 批数) 或 None"""
    ev, mv, nb = 0, 0, 0
    for (b, f) in cells:
        p = pat.format(b=b, f=f)
        if not os.path.exists(p):
            continue
        for r in json.load(open(p, encoding='utf-8'))['batches']:
            ev += r.get('evals', 0)
            mv += int(r.get('moved', 0) > 0)
            nb += 1
    return (ev / nb, 100.0 * mv / nb, nb) if nb else None


def seed_avg(ds):
    """几个种子逐架平均(成本对 (时间, 油) 是线性的, 先平均再算成本 = 成本的平均)"""
    ds = [d for d in ds if d]
    if not ds:
        return {}
    ks = set.intersection(*[set(d) for d in ds])
    return {k: (float(np.mean([d[k][0] for d in ds])), float(np.mean([d[k][1] for d in ds]))) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--ws3', default='0,500,1000')
    a = ap.parse_args()
    P = a.prefix
    cells = [tuple(c.split('_')) for c in a.cells.split(',')]
    bms = E2.bms_of(cells)
    print('=== 排序层公平对照: 负 = 比完整图 NAMOA* mc=2 便宜; p = 配对置换检验(总差, 未校正), * = p<0.05 ===')
    print('    评估/批 = 平均每批批评估次数(含 FCFS 那次和采纳后的整批重排); 毫秒/架 = 并行跑时的参考值(不含 DP)')
    for v in [int(x) for x in a.ws3.split(',')]:
        lam, T = v / 1000.0, TG(v)
        ref = E2.ref_of(P, v, cells)
        print(f'\n--- λ={lam:.1f} ---')
        data = {}
        for nm, p0, p10 in arms(P, T):
            d0, c0, (ok0, tot0), w0, n0 = E2.gather(p0, cells)
            d10, c10, _ok10, _w10, n10 = E2.gather(p10, cells)
            data[nm] = (d0, d10)
            ev = evals_of(p0, cells)
            r0 = W5.compare(ref, d0, lam, bms) if (ref and d0) else None
            r10 = W5.compare(ref, d10, lam, bms) if (ref and d10) else None
            evs = f'{ev[0]:5.2f}  动了顺序 {ev[1]:3.0f}%' if ev else '  缺 '
            ms = f'{w0 * 1000 / max(ok0, 1):5.0f}毫秒/架' if ok0 else ''
            miss = f'  [只有 {n0}/{n10} 格]' if min(n0, n10) < len(cells) else ''
            print(f'  {nm:12} 评估/批 {evs}  不加: {E2.fmt(r0)}  +DP10: {E2.fmt(r10)}  {ms}'
                  f'  排进 {ok0}/{tot0}  冲突 {c0}/{c10}{miss}')
        rs = seed_avg([data[f'随机·一败就停 #{k}'][0] for k in (1, 2, 3)]), \
            seed_avg([data[f'随机·一败就停 #{k}'][1] for k in (1, 2, 3)])
        rc = seed_avg([data[f'随机·用满8次 #{k}'][0] for k in (1, 2, 3)]), \
            seed_avg([data[f'随机·用满8次 #{k}'][1] for k in (1, 2, 3)])
        pairs = [(f'随机·一败就停 #{k}', LS, data[f'随机·一败就停 #{k}']) for k in (1, 2, 3)]
        pairs += [('随机·一败就停 3种子平均', LS, rs)]
        pairs += [(f'随机·用满8次 #{k}', LC, data[f'随机·用满8次 #{k}']) for k in (1, 2, 3)]
        pairs += [('随机·用满8次 3种子平均', LC, rc)]
        pairs += [(LC, LS, data[LC]), ('随机·用满8次 3种子平均', '随机·一败就停 3种子平均', rc)]
        base_of = {LS: data[LS], LC: data[LC], '随机·一败就停 3种子平均': rs}
        print('  配对差(正 = 前者更贵):')
        for nm, bn, (x0, x10) in pairs:
            b0, b10 = base_of[bn]
            r0 = W5.compare(b0, x0, lam, bms) if (b0 and x0) else None
            r10 = W5.compare(b10, x10, lam, bms) if (b10 and x10) else None
            print(f'    {nm:22} vs {bn:22}  不加: {E2.fmt(r0)}  +DP10: {E2.fmt(r10)}')
        dL = E2.gather(f'runs/{P}ofair/Ld_{T}_{{b}}_{{f}}.json', cells)[0]
        dR = data[LS][0]
        ks = set(dL) & set(dR)
        same = sum(1 for k in ks if abs(dL[k][0] - dR[k][0]) < 1e-6 and abs(dL[k][1] - dR[k][1]) < 1e-6)
        print(f'  回归(新代码不给新开关重跑 vs R3cNS): {same}/{len(ks)} 架逐架相同(R3cNS {len(dR)} 架, 重跑 {len(dL)} 架)')
    print('\n读法: 同停止规则那组只换了"谁来提议对调", 评估次数应当接近 —— 学出来的赢 = 排名本身有用;'
          '\n      同评估次数那组看多给的评估谁用得更好; 最后两行 = 多给评估本身值多少。')


if __name__ == '__main__':
    main()
