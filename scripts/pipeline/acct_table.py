# -*- coding: utf-8 -*-
r"""
acct_table.py —— (2026-10-21 组会后) 推迟出发 / 等待 的统一记账表 + "λ=1 为什么更差" 的证据(只读, 不改任何已有文件)
    python scripts/pipeline/acct_table.py --cells 2884_0.8,...,3400_1.3 [--prefix smoke_]

① 记账表: 方法 × 密度 × λ(0 / 0.5 / 1)
   所有方法同一个口径(只用每架的计费时间 T_i 和走过的逐边区间):
     没计费的延误 U = (最后一条边离开时刻 - 计划出发时刻) - T_i      -> U > 30 s 记为"推迟出发"(推迟按 60 s 一档)
     等待 = 机位等待(实际出发到进第一条边) + 节点等待(相邻两条边之间的空档, > 1 s 才算)
   我们的方法另有精确的出发时刻(start_used), 用来自检 U 的算法(打印一致率)。
   MARL / SP-Greedy 到点就走、从不推迟(堵住就在节点停, 停车计费), 所以它们的 U 应当 ≈ 0(自检)。
② λ 证据: IL(只用路由器) 和 IL+N+O+DP10 对 NAMOA*-2, λ = 0 / 0.5 / 1, 各密度:
     成本差按 离场/到达 × 同路线/异路线 拆开(占 NAMOA*-2 总成本的 %), 以及两边离场/到达的平均等待秒数
③ 模仿难度: 11 个最终路由器(从零训)在验证数据上的损失、段命中率、剖面命中率(fgrt 训练日志里最后一个 "<- 存" 的那一轮)
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp2_table as E2                                # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)
import stgt_rl_eval as S                               # noqa: E402

W5 = E2.W5
TG = E2.TG
DENS = (('0.8', '0.8x'), ('1', '1.0x'), ('1.3', '1.3x'))


# ------------------------------------------------------------------ 读数据
def scen_info(b, f):
    """-> ({id: (kind, 计划出发 绝对秒)}, t0 绝对秒)。t0 = 场景里最早的出发(= load_setup 的相对零点)。"""
    sc = json.load(open(E2.T8.scen_path(b, f), encoding='utf-8'))
    info = {}
    for bt in sc['batches']:
        for a in S._scenario_batch(bt):
            info[str(a['id'])] = (a['kind'], float(a['start_time']))
    return info, min(v[1] for v in info.values())


def recs_ours(p, t0):
    """order_search_batch / dp_post 输出 -> {id: (T, F, 区间[(in,out)] 绝对秒, 精确出发 绝对秒, 路线)}"""
    if not os.path.exists(p):
        return None
    out = {}
    for i, v in json.load(open(p, encoding='utf-8'))['aircraft'].items():
        if 'time' not in v or not v.get('segs'):
            continue
        itv = sorted((float(a) + t0, float(b) + t0) for (_e, a, b) in v['segs'])
        route = [str(e) for (e, _a, _b) in sorted(v['segs'], key=lambda s: float(s[1]))]
        out[str(i)] = (float(v['time']), float(v['fuel']), itv, float(v['start_used']) + t0, route)
    return out


def recs_marl(p, t0):
    if not os.path.exists(p):
        return None
    out = {}
    for i, v in json.load(open(p, encoding='utf-8'))['aircraft'].items():
        if 'time' not in v or not v.get('segs'):
            continue
        itv = sorted((float(a) + t0, float(b) + t0) for (_e, a, b) in v['segs'])
        route = [str(e) for (e, _a, _b) in sorted(v['segs'], key=lambda s: float(s[1]))]
        out[str(i)] = (float(v['time']), float(v['fuel']), itv, None, route)
    return out


def recs_namoa(d):
    """方法一产物目录 -> 同上(区间和时刻本来就是绝对秒)。路线 = 按进入时刻排好的边号(同 teacher2_check.load_ref)。"""
    if not os.path.exists(f'{d}/summary.json'):
        return None
    paths = {}
    pk = f'{d}/all_batches_paths.pkl'
    if os.path.exists(pk):
        paths = pickle.load(open(pk, 'rb'))
    else:
        for fp in sorted(glob.glob(f'{d}/batch*_sample*_paths.pkl')):
            paths.update(pickle.load(open(fp, 'rb')))
    cost = json.load(open(f'{d}/all_aircraft_costs.json', encoding='utf-8'))
    out = {}
    for aid, path in paths.items():
        c = cost.get(str(aid))
        if c is None:
            continue
        ets = sorted((float(t[0]), float(t[1]), str(eid)) for seg in path for eid, ts in seg[2]['et'].items() for t in ts)
        if not ets:
            continue
        out[str(aid)] = (float(c['time']), float(c['fuel']), [(a, b) for a, b, _e in ets], None, [e for _a, _b, e in ets])
    return out


def per_ac(rec, sched):
    """一架 -> (U 没计费延误 s, 机位等待 s, 节点等待 s, 等待次数, 精确推迟 s 或 None)"""
    T, _F, itv, start_exact, _r = rec
    first_in, last_out = itv[0][0], max(b for _a, b in itv)
    U = (last_out - sched) - T
    start = start_exact if start_exact is not None else sched + max(U, 0.0)
    stand = max(first_in - start, 0.0)
    node, n_w = 0.0, int(stand > 1.0)
    end = itv[0][1]
    for a, b in itv[1:]:
        if a - end > 1.0:
            node += a - end
            n_w += 1
        end = max(end, b)
    exact = (start_exact - sched) if start_exact is not None else None
    return U, stand, node, n_w, exact


# ------------------------------------------------------------------ 方法表
def methods(P, v, cells):
    T = TG(v)
    OF = f'runs/{P}fgrt_full_ord'
    marl = f'runs/{P}exp3_marl_{T}/{{b}}_{{f}}.json'
    if not glob.glob(marl.replace('{b}_{f}', '*')):
        marl = f'runs/{P}t8marl/{{b}}_{{f}}.json' if v == 500 else f'runs/{P}exp2_marl_{T}/{{b}}_{{f}}.json'
    gr = f'runs/{P}exp3_greedy_{T}/{{b}}_{{f}}.json'
    if not glob.glob(gr.replace('{b}_{f}', '*')):
        gr = f'runs/{P}t8marl_greedy/{{b}}_{{f}}.json' if v == 500 else f'runs/{P}exp2_greedy_{T}/{{b}}_{{f}}.json'
    return [
        ('NAMOA*-2', 'm1', None),                                      # 参照: W5.ref_dir
        ('NAMOA*-1', 'm1', f'runs/{P}fgm1_{T}_{{b}}_{{f}}'),
        ('NAMOA*-STGT-2', 'm1', E2.stgt2_pat(P, v, cells)),
        ('NAMOA*-STGT-1', 'm1', f'runs/{P}rdm1_{T}_{{b}}_{{f}}'),
        ('MARL', 'marl', marl),
        ('SP-Greedy', 'marl', gr),
        ('IL', 'ours', f'{OF}/R3_{T}_{{b}}_{{f}}.json'),
        ('IL+N+O', 'ours', f'{OF}/R3cNS_{T}_{{b}}_{{f}}.json'),
        ('IL+N+O+DP10', 'ours', f'{OF}/R3cNS_{T}_dp10_{{b}}_{{f}}.json'),
    ]


def load(P, v, kind, pat, b, f, t0):
    if kind == 'm1':
        d = W5.ref_dir(P, v, b, f) if pat is None else pat.format(b=b, f=f)
        return recs_namoa(d)
    p = pat.format(b=b, f=f)
    return recs_ours(p, t0) if kind == 'ours' else recs_marl(p, t0)


# ------------------------------------------------------------------ ① 记账表
def part1(P, cells, ws):
    print('=== ① 推迟出发 / 等待(所有方法同一口径; 推迟 = 没计费的延误 U > 30 s; 等待 = 机位 + 节点, 已计费) ===')
    print('    列: 推迟架数 / 合计分钟 / 最长分钟 | 有等待的架数 / 等待合计分钟 | 架数;  [自检] 我们的方法 U 法与精确出发时刻一致的比例')
    scen = {(b, f): scen_info(b, f) for (b, f) in cells}
    for v in ws:
        print(f'\n--- λ={v / 1000:.1f} ---')
        for nm, kind, pat in methods(P, v, cells):
            line = f'    {nm:14}'
            for fac, lab in DENS:
                cs = [(b, f) for (b, f) in cells if f == fac]
                n = npost = nwait = 0
                upost, umax, wsum = 0.0, 0.0, 0.0
                agree = tot_exact = 0
                miss = 0
                for (b, f) in cs:
                    info, t0 = scen[(b, f)]
                    R = load(P, v, kind, pat, b, f, t0)
                    if R is None:
                        miss += 1
                        continue
                    for i, rec in R.items():
                        if i not in info:
                            continue
                        U, stand, node, _nw, exact = per_ac(rec, info[i][1])
                        n += 1
                        if U > 30.0:
                            npost += 1
                            upost += U
                            umax = max(umax, U)
                        if stand + node > 1.0:
                            nwait += 1
                            wsum += stand + node
                        if exact is not None:
                            tot_exact += 1
                            agree += int((U > 30.0) == (exact > 30.0))
                if not cs:
                    continue
                if miss == len(cs):
                    line += f' | {lab} 缺'
                    continue
                chk = f' 自检{agree}/{tot_exact}' if tot_exact else ''
                line += (f' | {lab} {npost:3d}/{upost / 60:5.0f}/{umax / 60:3.0f}  {nwait:4d}/{wsum / 60:6.0f}  n={n}{chk}'
                         + (f' [缺{miss}格]' if miss else ''))
            print(line)


# ------------------------------------------------------------------ ② λ 证据
def part2(P, cells, ws):
    print('\n=== ② λ=1 为什么更差: 对 NAMOA*-2 的成本差拆分(占 NAMOA*-2 总成本 %), 以及离场/到达的平均等待(秒/架) ===')
    print('    同路线 = 走的边序列与 NAMOA*-2 完全相同。等待 = 机位 + 节点(已计费)。')
    scen = {(b, f): scen_info(b, f) for (b, f) in cells}
    for v in ws:
        lam = v / 1000.0
        cost = lambda r: lam * r[0] + (1 - lam) * r[1]       # noqa: E731
        print(f'\n--- λ={lam:.1f} ---')
        print(f'    {"":16}{"密度":>6}{"总差%":>8}{"离场%":>8}{"到达%":>8}{"同路线%":>9}{"异路线%":>9}{"异路线架":>9}'
              f'{"离场等待 我们/NAMOA":>22}{"到达等待 我们/NAMOA":>22}')
        for nm, pat in (('IL', 'R3_{T}'), ('IL+N+O+DP10', 'R3cNS_{T}_dp10')):
            for fac, lab in DENS + (('all', '合计'),):
                cs = [(b, f) for (b, f) in cells if fac == 'all' or f == fac]
                acc = {'tot': 0.0, 'dep': 0.0, 'arr': 0.0, 'same': 0.0, 'diff': 0.0}
                ref_tot, ndiff = 0.0, 0
                wt = {('dep', 'o'): [], ('dep', 'r'): [], ('arr', 'o'): [], ('arr', 'r'): []}
                for (b, f) in cs:
                    info, t0 = scen[(b, f)]
                    O = recs_ours(f'runs/{P}fgrt_full_ord/{pat.format(T=TG(v))}_{b}_{f}.json', t0)
                    Rf = recs_namoa(W5.ref_dir(P, v, b, f))
                    if not O or not Rf:
                        continue
                    for i in set(O) & set(Rf) & set(info):
                        kind = 'dep' if info[i][0].startswith('dep') else 'arr'
                        d = cost(O[i]) - cost(Rf[i])
                        ref_tot += cost(Rf[i])
                        acc['tot'] += d
                        acc[kind] += d
                        same = O[i][4] == Rf[i][4]
                        acc['same' if same else 'diff'] += d
                        ndiff += int(not same)
                        for who, rec in (('o', O[i]), ('r', Rf[i])):
                            _U, stand, node, _n, _e = per_ac(rec, info[i][1])
                            wt[(kind, who)].append(stand + node)
                if ref_tot <= 0:
                    print(f'    {nm:16}{lab:>6}  缺')
                    continue
                pc = {k: 100.0 * x / ref_tot for k, x in acc.items()}
                mw = {k: (np.mean(x) if x else float('nan')) for k, x in wt.items()}
                print(f'    {nm:16}{lab:>6}{pc["tot"]:>+8.2f}{pc["dep"]:>+8.2f}{pc["arr"]:>+8.2f}{pc["same"]:>+9.2f}{pc["diff"]:>+9.2f}'
                      f'{ndiff:>9d}{mw[("dep", "o")]:>12.1f} / {mw[("dep", "r")]:<7.1f}{mw[("arr", "o")]:>12.1f} / {mw[("arr", "r")]:<7.1f}')


# ------------------------------------------------------------------ ③ 模仿难度
def part3(P, ws11):
    print('\n=== ③ 模仿难度: 11 个最终路由器(从零训, 完整图标签)验证集上的最好一轮 ===')
    print(f'    {"λ":>4}{"轮数":>6}{"val 损失":>10}{"段命中":>9}{"剖面命中":>10}')
    pat = re.compile(r'ep\s+(\d+)/\d+:.*?val损失\s+([\d.]+)\s+段命中\s+([\d.]+)%\s+剖面命中\s+([\d.]+)%')
    for v in ws11:
        fp = f'runs/{P}fgrt_logs/train_full_{TG(v)}.log'
        if not os.path.exists(fp):
            print(f'    {v / 1000:>4.1f}  缺 {fp}')
            continue
        best, n_ep = None, 0
        for line in open(fp, encoding='utf-8', errors='replace'):
            m = pat.search(line)
            if m:
                n_ep += 1
                if '<- 存' in line:
                    best = m.groups()
        if best:
            print(f'    {v / 1000:>4.1f}{n_ep:>6d}{float(best[1]):>10.4f}{float(best[2]):>8.1f}%{float(best[3]):>9.1f}%')
        else:
            print(f'    {v / 1000:>4.1f}  日志里没有 "<- 存" 的轮次')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--ws3', default='0,500,1000')
    ap.add_argument('--ws11', default=','.join(str(v) for v in range(0, 1001, 100)))
    ap.add_argument('--parts', default='1,2,3')
    a = ap.parse_args()
    P = a.prefix
    cells = [tuple(c.split('_')) for c in a.cells.split(',')]
    ws3 = [int(x) for x in a.ws3.split(',')]
    parts = a.parts.split(',')
    if '1' in parts:
        part1(P, cells, ws3)
    if '2' in parts:
        part2(P, cells, ws3)
    if '3' in parts:
        part3(P, [int(x) for x in a.ws11.split(',')])


if __name__ == '__main__':
    main()
