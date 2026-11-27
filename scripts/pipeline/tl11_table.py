# -*- coding: utf-8 -*-
r"""
tl11_table.py —— run_tl11.sh 的汇总(09-29 组会第 4、5 点)
=================================================================================
    python scripts/pipeline/tl11_table.py                                  # grid-32
    python scripts/pipeline/tl11_table.py --prefix smoke_ --weights 0,500,1000 --blocks 3000 --facs 1

④ 迁移方式对照(11 个权重; 模型名见 run_tl11.sh):
  IND 各自从零训   UP 0 -> 1 单向迁移   DN 1 -> 0 单向迁移   BI 两头往中间(论文做法)
  NT  接过两端参数不训(0~0.4 用 λ=0 的, 0.5~1 用 λ=1 的)   MID 只用 λ=0.5 一个(不花钱的基线)
③ mc=10 下 STGT 版能否反超完整图版: λ=0.5 的 IND 模型, 第 3 / 3c(完整图) vs 第 4 / 7(STGT 闭环), mc=2 与标准 mc=10
成本一律按该权重: λ·时间 + (1-λ)·油; 4 块 × 3 密度合并, 按【批】bootstrap 95% CI; 显著 = CI 不含 0 且超过 0.3%。

出六样(每个臂 × 第 3 / 3c 行各一遍 ①②③, 然后 ④⑤⑥):
  ① 各做法 vs NAMOA*_λ(STGT 缩减图 + mc=2, 101 那轮的参照): 每个 λ 一行
  ② 各做法 vs IND(负号 = 该做法更便宜): 把"模型和 IND 不同"的权重合起来配对(同批所有权重一起重抽) + 逐权重 显著便宜/打平/显著贵 计数;
     另 BI vs UP、BI vs DN
  ③ 近似前沿(11 点): HV + C-metric, 算例平均
  ④ 训练代价与收敛: 每种做法总共训了几轮; 迁移步刚接过参数时(第 0 轮)的 val 损失离训完差多少
  ⑤ ③ 的答案: λ=0.5 下 3 / 3c / 4 / 7 × 两套菜单 —— vs NAMOA*(缩减图 mc=2)、vs 完整图 NAMOA*、冲突、ms/架(含 STGT)、
     7 vs 3c、4 vs 3、mc=10 vs mc=2;  若 run_mcprobe.sh 跑出了 STGT + NAMOA* mc=10(只几批), 也在共同飞机上对比
  ⑥ 调度 ms/架(并行跑的, 只看相对)
逐权重明细 -> runs/<前缀>tl11_perweight.csv, 全部数字 -> runs/<前缀>tl11_table.json
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table8 as T8                                    # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)
import tl_table as TT                                  # noqa: E402

VARS = ['IND', 'UP', 'DN', 'BI', 'NT', 'MID']
NAMES = {'IND': 'IND 各自从零训', 'UP': 'UP 0→1 单向', 'DN': 'DN 1→0 单向', 'BI': 'BI 两头往中间',
         'NT': 'NT 接参数不训', 'MID': 'MID 只用0.5', 'NAMOA': 'NAMOA*(缩减图)'}
ARMN = {'m2': 'mc=2(按各自 λ 挑剖面)', 'm10s': '标准 mc=10(按各自 λ 取前 10 条)'}
ARMS_SHORT = {'m2': 'mc=2', 'm10s': 'mc=10'}
ROWN = {'3': '第 3 行 只路由器(完整图)', '3c': '3c 路由器+提名器+排序层(完整图)',
        '4': '第 4 行 只路由器(STGT 闭环)', '7': '第 7 行 路由器+提名器+排序层(STGT 闭环)'}


def tg(v):
    return f'w{v:03d}'


def model_for(V, v, lo, hi):
    """同 run_tl11.sh 的 model_for。"""
    if V == 'IND':
        return f'ind_{tg(v)}'
    if V == 'UP':
        return f'ind_{tg(v)}' if v == lo else f'up_{tg(v)}'
    if V == 'DN':
        return f'ind_{tg(v)}' if v == hi else f'dn_{tg(v)}'
    if V == 'BI':
        if v in (lo, hi):
            return f'ind_{tg(v)}'
        return f'up_{tg(v)}' if v < 500 else f'dn_{tg(v)}'
    if V == 'NT':
        return f'ind_{tg(lo)}' if v < 500 else f'ind_{tg(hi)}'
    if V == 'MID':
        return 'ind_w500'
    raise ValueError(V)


def sym(r):
    if r is None:
        return '?'
    return '-' if r['verdict'].startswith('显著变好') else '+' if r['verdict'].startswith('显著变差') else '='


def fmt(r):
    if r is None:
        return '缺'
    s = sym(r)
    return f'{r["tot"]:+.2f}% [{r["ci"][0]:+.2f},{r["ci"][1]:+.2f}]{s if s != "=" else " "}'


def load_ord_full(p):
    """-> (per {i: (时间, 油)}, 占用区间, 调度秒, STGT 秒, 架数) 或 None。"""
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8'))
    ac = {i: v for i, v in d['aircraft'].items() if 'cost' in v and 'time' in v}
    per = {str(i): (float(v['time']), float(v['fuel'])) for i, v in ac.items()}
    itv = [(i, e, a, b) for i, v in ac.items() for (e, a, b) in v.get('segs', [])]
    return per, itv, float(d['wall']), float(d.get('stgt_s', 0.0)), len(d['aircraft'])


def load_m1(d):
    """方法一产物目录 -> (per, 调度秒, 架数) 或 None。"""
    if not os.path.exists(f'{d}/summary.json'):
        return None
    sm = json.load(open(f'{d}/summary.json', encoding='utf-8'))
    ac = json.load(open(f'{d}/all_aircraft_costs.json', encoding='utf-8'))
    return {str(i): (float(v['time']), float(v['fuel'])) for i, v in ac.items()}, float(sm['sched_s']), int(sm['n'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--weights', default=','.join(str(v) for v in range(0, 1001, 100)))
    ap.add_argument('--blocks', default=','.join(T8.BLOCKS))
    ap.add_argument('--facs', default=','.join(T8.FACS))
    ap.add_argument('--arms', default='m2,m10s')
    a = ap.parse_args()
    P = a.prefix
    WS = sorted(int(x) for x in a.weights.split(','))
    LO, HI = WS[0], WS[-1]
    ARMS = a.arms.split(',')
    cells = [(b, f) for b in a.blocks.split(',') for f in a.facs.split(',') if os.path.exists(T8.scen_path(b, f))]
    bmaps, off, nb_tot = {}, {}, 0
    for (b, f) in cells:
        bm, nb = T8.batch_of(b, f)
        bmaps[(b, f)], off[(b, f)] = bm, nb_tot
        nb_tot += nb
    ORD = f'runs/{P}tl11_ord'
    out = {'weights': WS}
    rows_csv = []
    print(f'=== 迁移方式对照(11 权重) + mc=10 下 STGT 版 vs 完整图版: {len(WS)} 个权重, {len(cells)} 个算例(块×密度), 共 {nb_tot} 批 ===')
    print('    成本 = λ·时间 + (1-λ)·油; 配对差按【批】bootstrap 95% CI; * / 符号 = 显著(CI 不含 0 且超过 0.3%); 负号 = 后者更便宜\n')

    def put(dst, per, cell):
        for i, v in per.items():
            if i in bmaps[cell]:
                dst[cell + (i,)] = v

    def as_data(per, v, pre=()):                      # 键 = (前缀…, 块, 密度, 飞机); 批号 = 全局批号
        L = v / 1000.0
        return {pre + k: {'cost': L * x[0] + (1 - L) * x[1], 'batch': off[k[-3:-1]] + bmaps[k[-3:-1]][k[-1]],
                          'len': 1.0, 'sp': 1.0} for k, x in per.items()}

    # ---- 参照: NAMOA*_λ(缩减图 mc=2, 101 那轮) ----
    ref, ref_t = {}, {}
    for v in WS:
        ref[v], s_, n_ = {}, 0.0, 0
        for c in cells:
            x = TT.load_ref(P, tg(v), *c)
            if x is None:
                continue
            put(ref[v], x[0], c)
            s_, n_ = s_ + x[1], n_ + x[2]
        ref_t[v] = (s_ / n_ * 1000) if n_ else None
    print(f'  覆盖: NAMOA*_λ 参照 {sum(1 for v in WS if ref[v])}/{len(WS)} 个权重有数据')
    same = []
    for v0, v1 in zip(WS[:-1], WS[1:]):
        com = set(ref[v0]) & set(ref[v1])
        if com:
            same.append((v0, v1, sum(1 for k in com if ref[v0][k] == ref[v1][k]) / len(com)))
    if same:
        print('  NAMOA* 相邻两个权重(差 0.1)的解逐架相同的比例: ' + '  '.join(f'{x / 1000:.1f}~{y / 1000:.1f} {s * 100:.0f}%' for x, y, s in same))
    print()

    def load_res(arm, row, name, v):
        per, itv, w_, st_, n = {}, {}, 0.0, 0.0, 0   # itv 按算例分开: 不同算例的飞机互不相干, 混在一起算冲突是错的
        for c in cells:
            x = load_ord_full(f'{ORD}/{arm}/R{row}_{name}_e{tg(v)}_{c[0]}_{c[1]}.json')
            if x is None:
                continue
            put(per, x[0], c)
            itv[c] = x[1]
            w_, st_, n = w_ + x[2], st_ + x[3], n + x[4]
        return per, itv, w_, st_, n

    def pooled(pairs):
        """pairs: [(v, 参照 per, 对象 per)] -> 合并后配对(同批所有权重一起重抽)。"""
        A_, B_ = {}, {}
        for v, pa, pb in pairs:
            if pa and pb:
                A_.update(as_data(pa, v, (v,)))
                B_.update(as_data(pb, v, (v,)))
        if not A_:
            return None
        return T8.paired(A_, B_)[1]

    for arm in ARMS:
        for row in ['3', '3c']:
            key = f'{arm}_R{row}'
            O = out.setdefault(key, {})
            res, wall = {}, {}
            for V in VARS:
                res[V], wall[V] = {}, [0.0, 0]
                for v in WS:
                    per, _itv, w_, _st, n = load_res(arm, row, model_for(V, v, LO, HI), v)
                    res[V][v] = per
                    wall[V][0] += w_
                    wall[V][1] += n
            print(f'################ {ARMN.get(arm, arm)} | {ROWN[row]} ################')

            # ① vs NAMOA*
            per_w = {}
            for V in VARS:
                for v in WS:
                    if res[V][v] and ref[v]:
                        per_w[(V, v)] = T8.paired(as_data(ref[v], v), as_data(res[V][v], v))[1]
            print(f'  ① 各做法 vs NAMOA*_λ(正号 = 比 NAMOA* 贵; 末列 = {len(WS)} 个权重里 显著便宜/打平/显著贵):')
            print(f'    {"λ":>5}' + ''.join(f'{NAMES[V]:>24}' for V in VARS))
            for v in WS:
                print(f'    {v / 1000:>5.1f}' + ''.join(f' {fmt(per_w.get((V, v))):>25}' for V in VARS))
            cnt = []
            for V in VARS:
                rs = [per_w[(V, v)] for v in WS if per_w.get((V, v))]
                c = {s: sum(1 for r in rs if sym(r) == s) for s in '-=+'}
                O.setdefault('vs_namoa_count', {})[V] = c
                O.setdefault('vs_namoa_mean', {})[V] = float(np.mean([r['tot'] for r in rs])) if rs else None
                cnt.append(f'{c["-"]}/{c["="]}/{c["+"]} 均{np.mean([r["tot"] for r in rs]):+.2f}%' if rs else '缺')
            print(f'    {"计数":>5}' + ''.join(f' {x:>25}' for x in cnt))

            # ② vs IND
            print('  ② 各做法 vs IND 各自从零训(负号 = 该做法更便宜; 只合"模型和 IND 不同"的权重, 同批所有权重一起重抽):')
            cmp_list = [(V, 'IND') for V in VARS if V != 'IND'] + [('BI', 'UP'), ('BI', 'DN'), ('UP', 'DN')]
            for X, Y in cmp_list:
                ws_ = [v for v in WS if model_for(X, v, LO, HI) != model_for(Y, v, LO, HI)]
                r = pooled([(v, res[Y][v], res[X][v]) for v in ws_])
                pw = [T8.paired(as_data(res[Y][v], v), as_data(res[X][v], v))[1] for v in ws_ if res[X][v] and res[Y][v]]
                c = {s: sum(1 for q in pw if sym(q) == s) for s in '-=+'}
                print(f'    {X:>3} vs {Y:<3}  合并 {len(ws_):>2} 个权重: {fmt(r):<28}  逐权重 {X} 显著便宜/打平/显著贵 = {c["-"]}/{c["="]}/{c["+"]}')
                O.setdefault('pair', {})[f'{X}_vs_{Y}'] = r and {k: r[k] for k in ('tot', 'ci', 'verdict')}

            # ③ 前沿
            meths = ['NAMOA'] + VARS
            srcs = {'NAMOA': ref}
            srcs.update(res)
            hv, cm, n_used = {m: [] for m in meths}, {}, 0
            for c in cells:
                ok = [m for m in meths if all(any(k[:2] == c for k in srcs[m][v]) for v in WS)]
                if len(ok) < 2:
                    continue
                pts = {}
                for v in WS:
                    common = set.intersection(*[{k for k in srcs[m][v] if k[:2] == c} for m in ok])
                    for m in ok:
                        pts.setdefault(m, []).append((sum(srcs[m][v][k][0] for k in common), sum(srcs[m][v][k][1] for k in common)))
                allp = [p for m in ok for p in pts[m]]
                lo = [min(p[j] for p in allp) for j in (0, 1)]
                hi = [max(p[j] for p in allp) for j in (0, 1)]
                npts = {m: [tuple((p[j] - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.0 for j in (0, 1)) for p in pts[m]]
                        for m in ok}
                n_used += 1
                for m in ok:
                    hv[m].append(TT.hv2d(npts[m]))
                for x in ok:
                    for y in ok:
                        if x != y:
                            cm.setdefault((x, y), []).append(TT.cmetric(npts[x], npts[y]))
            print(f'  ③ 近似前沿({len(WS)} 点, {n_used} 个算例平均; HV 越大越好; C(X,Y) = Y 被 X 支配的比例):')
            print(f'    {"做法":<16}{"HV":>7}{"C(它,NAMOA*)":>14}{"C(NAMOA*,它)":>14}{"C(它,IND)":>11}{"C(IND,它)":>11}')
            for m in meths:
                if not hv[m]:
                    print(f'    {NAMES[m]:<16} 缺数据')
                    continue
                cs = [np.mean(cm.get(p, [np.nan])) for p in ((m, 'NAMOA'), ('NAMOA', m), (m, 'IND'), ('IND', m))]
                print(f'    {NAMES[m]:<16}{np.mean(hv[m]):>7.3f}{cs[0]:>14.2f}{cs[1]:>14.2f}{cs[2]:>11.2f}{cs[3]:>11.2f}')
                O.setdefault('front', {})[m] = {'hv': float(np.mean(hv[m])), 'n_cells': len(hv[m])}

            print('  ⑥ 调度 ms/架: NAMOA*(缩减图 mc=2) 中位 ' +
                  (f'{np.median([t for t in ref_t.values() if t]):.0f}' if any(ref_t.values()) else '缺') + ' | ' +
                  '   '.join(f'{V} {wall[V][0] / wall[V][1] * 1000:.0f}' for V in VARS if wall[V][1]))
            print()
            for v in WS:
                r_ = {'arm': arm, 'row': row, 'lambda': v / 1000}
                for V in VARS:
                    r = per_w.get((V, v))
                    r_[f'{V}_model'] = model_for(V, v, LO, HI)
                    r_[f'{V}_vs_namoa'] = r and round(r['tot'], 4)
                    r_[f'{V}_vs_namoa_lo'] = r and round(r['ci'][0], 4)
                    r_[f'{V}_vs_namoa_hi'] = r and round(r['ci'][1], 4)
                    if res[V][v]:
                        r_[f'{V}_time'] = sum(x[0] for x in res[V][v].values())
                        r_[f'{V}_fuel'] = sum(x[1] for x in res[V][v].values())
                if ref[v]:
                    r_['namoa_time'] = sum(x[0] for x in ref[v].values())
                    r_['namoa_fuel'] = sum(x[1] for x in ref[v].values())
                rows_csv.append(r_)

        # ④ 训练代价与收敛
        print(f'  ④ 训练代价与收敛[{ARMN.get(arm, arm)}](第 0 轮 = 刚接过上一个模型的参数时):')
        conv = {}
        for fn in sorted(glob.glob(f'runs/{P}tl11_logs/train_{arm}_*.log')):
            name = os.path.basename(fn)[len(f'train_{arm}_'):-4]
            L = TT.parse_log(fn)
            if L:
                best = min(L[1:] or L, key=lambda x: x[1])
                conv[name] = {'epochs': max(e for e, _v, _s in L), 'best_ep': best[0], 'val0': L[0][1], 'val_best': best[1]}
        if not conv:
            print('    没有训练日志')
        else:
            ep = {n: c['epochs'] for n, c in conv.items()}
            usedby = {V: sorted({model_for(V, v, LO, HI) for v in WS}) for V in VARS}
            print(f'    {"做法":<16}{"模型数":>6}{"总轮数":>8}{"占 IND":>8}   val 损失(最好) 相对同权重 IND 的差(中位)')
            tot_ind = sum(ep.get(n, 0) for n in usedby['IND'])
            for V in VARS:
                ms = usedby[V]
                tot = sum(ep.get(n, 0) for n in ms)
                miss = [n for n in ms if n not in ep]
                dv = []
                for v in WS:
                    n, ni = model_for(V, v, LO, HI), model_for('IND', v, LO, HI)
                    # 只有在本权重数据上训过的模型(UP/DN/BI)val 集才和 IND 相同(同缓存 + 同种子切分); NT/MID 的 val 是别的权重的
                    if V in ('UP', 'DN', 'BI') and n != ni and n in conv and ni in conv:
                        dv.append((conv[n]['val_best'] - conv[ni]['val_best']) / conv[ni]['val_best'] * 100)
                print(f'    {NAMES[V]:<16}{len(ms):>6}{tot:>8}{tot / max(tot_ind, 1) * 100:>7.0f}%   '
                      + (f'{np.median(dv):+.2f}%' if dv else '—') + (f'  [缺日志 {miss}]' if miss else ''))
            for pfx, nm in (('up', 'UP 0→1'), ('dn', 'DN 1→0')):
                st = sorted([(n, c) for n, c in conv.items() if n.startswith(pfx + '_')],
                            key=lambda x: int(x[0][4:]) if pfx == 'up' else -int(x[0][4:]))
                if st:
                    gain = [(c['val0'] - c['val_best']) / c['val0'] * 100 for _n, c in st if c['val0'] > 0]
                    print(f'    {nm}: 迁移步 {len(st)} 个, 每步 中位 {np.median([c["epochs"] for _n, c in st]):.0f} 轮; '
                          f'接过来时 val 离训完只差 中位 {np.median(gain):.1f}%  | '
                          + ' '.join(f'{n[3:]}:{c["epochs"]}轮' for n, c in st))
            for n in sorted(x for x in conv if x.startswith('ind_')):
                c = conv[n]
                print(f'      {n}: 从零 {c["epochs"]} 轮(最好在第 {c["best_ep"]} 轮) val {c["val0"]:.4f} -> {c["val_best"]:.4f}')
        out[f'{arm}_conv'] = conv
        print()

    # ⑤ ③ 的答案: λ=0.5
    print('################ ⑤ mc=10 下 STGT 版能否反超完整图版(λ=0.5, IND 模型) ################')
    v = 500
    if v not in WS:
        print('  λ=0.5 不在权重里, 跳过')
    else:
        fg, fg_ok = {}, False
        for c in cells:
            x = load_m1(f'runs/{P}t8fg_{c[0]}_{c[1]}')
            if x:
                put(fg, x[0], c)
                fg_ok = True
        probe = {}
        for mc in (3, 4, 6, 10):
            probe[mc] = {}
            for c in cells:
                x = load_m1(f'runs/{P}mcp_mc{mc}_{c[0]}_{c[1]}')
                if x:
                    put(probe[mc], x[0], c)
        R5, info = {}, {}
        for arm in ARMS:
            for row in ['3', '3c', '4', '7']:
                per, itv, w_, st_, n = load_res(arm, row, 'ind_w500', v)
                R5[(arm, row)] = per
                info[(arm, row)] = (itv, w_, st_, n)
        print(f'  {"":<37}{"vs NAMOA*(缩减图 mc=2)":>30}{"vs 完整图 NAMOA*":>30}{"冲突":>6}{"ms/架 排":>9}{"+STGT":>7}')
        for arm in ARMS:
            for row in ['3', '3c', '4', '7']:
                per = R5[(arm, row)]
                itv, w_, st_, n = info[(arm, row)]
                if not per:
                    print(f'  {ARMS_SHORT.get(arm, arm):<6} {ROWN[row]:<30} 缺数据')
                    continue
                r1 = T8.paired(as_data(ref[v], v), as_data(per, v))[1] if ref[v] else None
                r2 = T8.paired(as_data(fg, v), as_data(per, v))[1] if fg_ok else None
                ncf = sum(T8.conflicts(L) for L in itv.values()) if itv else '?'   # 每个算例各算再相加(同 table8)
                print(f'  {ARMS_SHORT.get(arm, arm):<6} {ROWN[row]:<30}{fmt(r1):>30}{fmt(r2):>30}{ncf:>6}'
                      f'{w_ / max(n, 1) * 1000:>9.0f}{st_ / max(n, 1) * 1000:>7.0f}')
                out.setdefault('q3', {})[f'{arm}_R{row}'] = {'vs_namoa': r1 and {k: r1[k] for k in ('tot', 'ci', 'verdict')},
                                                             'vs_fg': r2 and {k: r2[k] for k in ('tot', 'ci', 'verdict')},
                                                             'conflicts': ncf, 'ms_sched': w_ / max(n, 1) * 1000,
                                                             'ms_stgt': st_ / max(n, 1) * 1000}
        print('  配对(负号 = 后者更便宜):')
        pairs = []
        for arm in ARMS:
            pairs += [((arm, '3c'), (arm, '7'), f'{arm}: 7(STGT) vs 3c(完整图)'),
                      ((arm, '3'), (arm, '4'), f'{arm}: 4(STGT) vs 3(完整图)'),
                      ((arm, '3'), (arm, '3c'), f'{arm}: 3c vs 3(提名器+排序层的贡献)')]
        if 'm2' in ARMS:
            for arm in ARMS:
                if arm != 'm2':
                    pairs += [(('m2', r), (arm, r), f'{arm} vs m2 同为 {ROWN[r][:6]}') for r in ['3', '3c', '4', '7']]
        for x, y, lab in pairs:
            if R5.get(x) and R5.get(y):
                s_, r = T8.paired(as_data(R5[x], v), as_data(R5[y], v))
                print(f'    {lab:<40} {s_}')
                out.setdefault('q3_pairs', {})[lab] = r and {k: r[k] for k in ('tot', 'ci', 'verdict')}
            else:
                print(f'    {lab:<40} 缺数据')
        for mc, pm in probe.items():
            if not pm:
                continue
            print(f'  STGT + NAMOA* mc={mc}(run_mcprobe.sh, 只跑了几批 -> 只在共同飞机上比; 负号 = 后者更便宜):')
            base = {k: x for k, x in ref[v].items() if k in pm}
            s0, _r = T8.paired(as_data(base, v), as_data(pm, v))
            print(f'    NAMOA* mc={mc} vs mc=2(同缩减图)                {s0}   ({len(pm)} 架)')
            for arm in ARMS:
                for row in ['3c', '7']:
                    if R5.get((arm, row)):
                        s_, _r = T8.paired(as_data(pm, v), as_data({k: x for k, x in R5[(arm, row)].items() if k in pm}, v))
                        print(f'    {arm} {row} vs NAMOA* mc={mc}{"":<22} {s_}')

    if rows_csv:
        fn = f'runs/{P}tl11_perweight.csv'
        keys = sorted({k for r in rows_csv for k in r}, key=lambda k: (k not in ('arm', 'row', 'lambda'), k))
        with open(fn, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_csv)
        print(f'\n逐权重明细 -> {fn}')
    js = f'runs/{P}tl11_table.json'
    json.dump(out, open(js, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print(f'已存 {js}')


if __name__ == '__main__':
    main()
