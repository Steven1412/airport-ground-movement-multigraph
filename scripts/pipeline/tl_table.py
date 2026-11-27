# -*- coding: utf-8 -*-
r"""
tl_table.py —— run_tl.sh 的汇总: 迁移学习框架(照 SSRN 6601235, 分解 + 每子问题一个网络 + 邻居参数迁移)
=================================================================================
    python scripts/pipeline/tl_table.py                 # 正式产物
    python scripts/pipeline/tl_table.py --prefix smoke_ --blocks 3000 --facs 1

做法(模型名见 run_tl.sh):
  TL  = 论文做法: 两头(λ=1, λ=0)从零训满, 中间的用相邻已训好的网络初始化再训 ES 轮
  SCF = 每个权重从零训满 EF 轮(不迁移)        SCS = 中间三个权重从零只训 ES 轮(和 TL 同预算; 两头同 TL)
  MID = 只用 λ=0.5 那一个模型(不花钱的基线)    UNI = 一个网络吃偏好输入(论文 future work)
  NAMOA* = 各权重的精确解(STGT_w 缩减图, 同方法一) = 参照前沿

出五样(成本一律按该权重: λ·时间 + (1-λ)·油; 4 块 × 3 密度合并, 按【批】bootstrap, 0.3% 以内不算数):
  ① 各做法 vs 该权重的 NAMOA*
  ② 迁移的价值: TL vs SCS / SCF / MID / UNI(同一权重、同一批飞机配对)
  ③ 近似前沿(论文 4.3): 每个算例(块×密度)每种做法 5 个点 (Σ时间, Σ油), 只用所有做法都排出来的飞机;
     两个目标按该算例所有点的最小/最大归一化, 参考点 = 观测到的最差值 (1,1) -> HV(越大越好) + C-metric(越大越好), 算例间平均
  ④ 收敛(论文的卖点"加速收敛"): 训练日志逐轮 val 损失, 迁移版几轮追上从零训满的最好值(同权重的 val 集相同: 同数据 + 种子 42)
  ⑤ 运行时间: 调度 ms/架(只算排飞机, 同 8 算法表口径)
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table8 as T8                                    # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)

WTAGS = ['w1000', 'w750', 'w500', 'w250', 'w000']
MIDTAGS = ['w750', 'w500', 'w250']
VARIANTS = {
    'TL': lambda t: {'w1000': 'scf_w1000', 'w000': 'scf_w000'}.get(t, f'tl_{t}'),
    'SCF': lambda t: f'scf_{t}',
    'SCS': lambda t: {'w1000': 'scf_w1000', 'w000': 'scf_w000'}.get(t, f'scs_{t}'),
    'MID': lambda t: 'scf_w500',
    'UNI': lambda t: 'uni',
}
NAMES = {'TL': 'TL 论文做法(邻居迁移)', 'SCF': 'SCF 每权重从零训满', 'SCS': 'SCS 同预算从零',
         'MID': 'MID 只用 λ=0.5 一个', 'UNI': 'UNI 一个网络吃偏好', 'NAMOA': 'NAMOA*(参照)'}


def lam(t):
    return int(t[1:]) / 1000.0


def load_ord(p):
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8'))
    per = {str(i): (float(v['time']), float(v['fuel'])) for i, v in d['aircraft'].items() if 'cost' in v and 'time' in v}
    return per, float(d['wall']), len(d['aircraft'])


def load_ref(P, t, b, f):
    d = f'runs/{P}tlm1_{t}_{b}_{f}'
    if not os.path.exists(f'{d}/summary.json') and t == 'w500' and not P:
        d = f'runs/t8m1_w500_{b}_{f}'                  # λ=0.5 的参照 run_stgtw.sh 已跑过(同一条命令)
    if not os.path.exists(f'{d}/summary.json'):
        return None
    sm = json.load(open(f'{d}/summary.json', encoding='utf-8'))
    ac = json.load(open(f'{d}/all_aircraft_costs.json', encoding='utf-8'))
    return {str(i): (float(v['time']), float(v['fuel'])) for i, v in ac.items()}, float(sm['sched_s']), int(sm['n'])


def hv2d(pts):
    """归一化后的点(越小越好), 参考点 (1,1) -> 支配面积。"""
    nd = nondom(pts)
    nd.sort()
    hv = 0.0
    for i, (x, y) in enumerate(nd):
        xn = nd[i + 1][0] if i + 1 < len(nd) else 1.0
        hv += max(0.0, xn - x) * max(0.0, 1.0 - y)
    return hv


def nondom(pts):
    return [p for p in pts if not any((q[0] <= p[0] and q[1] <= p[1]) and q != p for q in pts)]


def cmetric(X, Y):
    """C(X,Y) = Y 里被 X 中某点弱支配的比例(Zitzler 1999, 论文 4.3.1)。"""
    X, Y = nondom(X), nondom(Y)
    return sum(1 for y in Y if any(x[0] <= y[0] and x[1] <= y[1] for x in X)) / max(len(Y), 1)


def parse_log(p):
    """训练日志 -> [(轮, val损失, 段命中%)], 第 0 轮 = 训练前(迁移版就是"刚接过邻居参数"时)。"""
    if not os.path.exists(p):
        return None
    out = []
    for ln in open(p, encoding='utf-8', errors='replace'):
        m = re.search(r'训练前: val损失 ([\d.]+)\s+段命中\s+([\d.]+)%', ln)
        if m:
            out.append((0, float(m.group(1)), float(m.group(2))))
        m = re.search(r'ep\s+(\d+)/\d+: 训练损失 [\d.]+\s+val损失 ([\d.]+)\s+段命中\s+([\d.]+)%', ln)
        if m:
            out.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    return out or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--arms', default='m2,m10n')
    ap.add_argument('--blocks', default=','.join(T8.BLOCKS))
    ap.add_argument('--facs', default=','.join(T8.FACS))
    a = ap.parse_args()
    P = a.prefix
    cells = [(b, f) for b in a.blocks.split(',') for f in a.facs.split(',') if os.path.exists(T8.scen_path(b, f))]
    bmaps, off, nb_tot = {}, {}, 0
    for (b, f) in cells:
        bm, nb = T8.batch_of(b, f)
        bmaps[(b, f)], off[(b, f)] = bm, nb_tot
        nb_tot += nb
    out = {}
    print(f'=== 迁移学习框架(照 SSRN 6601235): 5 个子问题 λ = 1/0.75/0.5/0.25/0, {len(cells)} 个算例(块×密度), 共 {nb_tot} 批 ===')
    print('    成本 = λ·时间 + (1-λ)·油; 配对差按【批】bootstrap 95% CI; * = 显著且超过 0.3% 噪声; 负号 = 前者更便宜\n')

    # ---- 参照(两套菜单共用: NAMOA* 只有 mc=2 的) ----
    ref, ref_t = {}, {}
    for t in WTAGS:
        ref[t], s_, n_ = {}, 0.0, 0
        for (b, f) in cells:
            x = load_ref(P, t, b, f)
            if x is None:
                continue
            per, sched, n = x
            s_, n_ = s_ + sched, n_ + n
            for i, v in per.items():
                if i in bmaps[(b, f)]:
                    ref[t][(b, f, i)] = v
        ref_t[t] = (s_ / n_ * 1000) if n_ else None

    def as_data(per, t):                              # 键 = (块, 密度, 飞机); 批号全局重排(同 table8)
        L = lam(t)
        return {k: {'cost': L * v[0] + (1 - L) * v[1], 'batch': off[k[:2]] + bmaps[k[:2]][k[2]],
                    'len': 1.0, 'sp': 1.0} for k, v in per.items()}

    for arm in a.arms.split(','):
        rows_ = ['3', '3c'] if arm == 'm2' else ['3']
        for row in rows_:
            vars_ = [v for v in VARIANTS if not (row == '3c' and v == 'SCS')]
            res, wall = {}, {}                          # res[做法][权重] = {全局 id: (时间, 油)}
            for v in vars_:
                res[v], wall[v] = {}, [0.0, 0]
                for t in WTAGS:
                    res[v][t] = {}
                    for (b, f) in cells:
                        x = load_ord(f'runs/{P}tl_ord/{arm}/R{row}_{VARIANTS[v](t)}_e{t}_{b}_{f}.json')
                        if x is None:
                            continue
                        per, w_, n = x
                        wall[v][0] += w_
                        wall[v][1] += n
                        for i, vv in per.items():
                            if i in bmaps[(b, f)]:
                                res[v][t][(b, f, i)] = vv
            key = f'{arm}_R{row}'
            out[key] = {}
            _menu = 'mc=2 按偏好挑剖面' if arm == 'm2' else 'mc=10 中性菜单(NAMOA* 参照仍是 mc=2 的)'
            _rn = '只路由器(第 3 行口径)' if row == '3' else '路由器 + 提名器 + 排序层(3c 口径)'
            print(f'################ 菜单 {_menu} | {_rn} ################')

            # ① vs NAMOA*
            print(f'  ① 各做法 vs 该权重的 NAMOA*:')
            print(f'    {"做法":<22}' + ''.join(f'{"λ=" + str(lam(t)):>24}' for t in WTAGS))
            for v in vars_:
                cells_s = []
                for t in WTAGS:
                    if not res[v][t] or not ref[t]:
                        cells_s.append(f'{"缺数据":>24}')
                        continue
                    s_, r_ = T8.paired(as_data(ref[t], t), as_data(res[v][t], t))
                    cells_s.append(f' {s_:>23}')
                    out[key].setdefault('vs_namoa', {}).setdefault(v, {})[t] = r_ and {k: r_[k] for k in ('tot', 'ci', 'verdict')}
                print(f'    {NAMES[v]:<20}' + ''.join(cells_s))

            # ② 迁移的价值
            print(f'  ② 迁移的价值(TL vs 别的做法, 同权重同飞机配对; 负号 = TL 更便宜):')
            for v in [x for x in vars_ if x != 'TL']:
                cells_s = []
                for t in WTAGS:
                    if VARIANTS['TL'](t) == VARIANTS[v](t):
                        cells_s.append(f'{"(同一个模型)":>24}')
                        continue
                    if not res[v][t] or not res['TL'][t]:
                        cells_s.append(f'{"缺数据":>24}')
                        continue
                    s_, r_ = T8.paired(as_data(res[v][t], t), as_data(res['TL'][t], t))
                    cells_s.append(f' {s_:>23}')
                    out[key].setdefault('tl_vs', {}).setdefault(v, {})[t] = r_ and {k: r_[k] for k in ('tot', 'ci', 'verdict')}
                print(f'    TL vs {v:<16}' + ''.join(cells_s))

            # ③ 近似前沿
            meths = ['NAMOA'] + vars_
            hv, cm, n_used = {m: [] for m in meths}, {}, 0
            for (b, f) in cells:
                srcs = {'NAMOA': ref}
                srcs.update(res)
                ok = [m for m in meths if all(any(k[:2] == (b, f) for k in srcs[m][t]) for t in WTAGS)]
                if len(ok) < 2:
                    continue
                pts = {}
                for t in WTAGS:
                    common = set.intersection(*[{k for k in srcs[m][t] if k[:2] == (b, f)} for m in ok])
                    for m in ok:
                        pts.setdefault(m, []).append((sum(srcs[m][t][k][0] for k in common),
                                                      sum(srcs[m][t][k][1] for k in common)))
                allp = [p for m in ok for p in pts[m]]
                lo = [min(p[j] for p in allp) for j in (0, 1)]
                hi = [max(p[j] for p in allp) for j in (0, 1)]
                nz = [[(p[j] - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.0 for j in (0, 1)] for p in allp]
                it = iter(nz)
                npts = {m: [tuple(next(it)) for _ in pts[m]] for m in ok}
                n_used += 1
                for m in ok:
                    hv[m].append(hv2d(npts[m]))
                for x in ok:
                    for y in ok:
                        if x != y:
                            cm.setdefault((x, y), []).append(cmetric(npts[x], npts[y]))
            print(f'  ③ 近似前沿(论文 4.3; {n_used} 个算例平均; HV 越大越好, C(X,Y) = Y 被 X 支配的比例):')
            print(f'    {"做法":<22}{"HV":>8}{"C(做法,NAMOA*)":>16}{"C(NAMOA*,做法)":>16}{"C(TL,做法)":>12}{"C(做法,TL)":>12}')
            for m in meths:
                if not hv[m]:
                    print(f'    {NAMES[m]:<20}  缺数据')
                    continue
                c1 = np.mean(cm.get((m, 'NAMOA'), [np.nan]))
                c2 = np.mean(cm.get(('NAMOA', m), [np.nan]))
                c3 = np.mean(cm.get(('TL', m), [np.nan]))
                c4 = np.mean(cm.get((m, 'TL'), [np.nan]))
                print(f'    {NAMES[m]:<20}{np.mean(hv[m]):>8.3f}{c1:>16.2f}{c2:>16.2f}{c3:>12.2f}{c4:>12.2f}')
                out[key].setdefault('front', {})[m] = {'hv': float(np.mean(hv[m])), 'n_cells': len(hv[m])}

            # ⑤ 运行时间
            print(f'  ⑤ 调度耗时(ms/架, 只算排飞机):  NAMOA* ' +
                  ' / '.join(f'λ={lam(t)} {ref_t[t]:.0f}' if ref_t[t] else f'λ={lam(t)} 缺' for t in WTAGS))
            print('    ' + '   '.join(f'{v} {wall[v][0] / wall[v][1] * 1000:.0f}' for v in vars_ if wall[v][1]))
            print()

        # ④ 收敛(每个臂一次, 和评估行无关)
        print(f'  ④ 收敛[{arm}](val 损失; 第 0 轮 = 训练前, 迁移版此时已接过邻居参数):')
        print(f'    {"权重":<8}{"SCF 最好(第几轮)":>18}{"SCF 第0轮":>11}{"TL 第0轮":>10}{"TL 追上SCF最好×1.01":>22}'
              f'{"TL 最好":>9}{"SCS 最好":>10}')
        for t in MIDTAGS:
            L = {n: parse_log(f'runs/{P}tl_logs/train_{arm}_{n}_{t}.log') for n in ('scf', 'tl', 'scs')}
            if not L['scf'] or not L['tl']:
                print(f'    {t:<8}缺日志')
                continue
            best_scf = min(L['scf'][1:] or L['scf'], key=lambda x: x[1])
            tgt = best_scf[1] * 1.01
            hit = next((e for e, v, _s in L['tl'] if e > 0 and v <= tgt), None)
            tl_best = min(v for e, v, _s in L['tl'] if e > 0) if len(L['tl']) > 1 else float('nan')
            scs_best = min(v for e, v, _s in L['scs'] if e > 0) if L['scs'] and len(L['scs']) > 1 else float('nan')
            print(f'    {t:<8}{best_scf[1]:>10.4f}(第{best_scf[0]:>2}轮){L["scf"][0][1]:>11.4f}{L["tl"][0][1]:>10.4f}'
                  f'{("第 %d 轮" % hit) if hit else "没追上":>22}{tl_best:>9.4f}{scs_best:>10.4f}')
            out.setdefault(f'{arm}_conv', {})[t] = {'scf_best': best_scf, 'tl_ep0': L['tl'][0][1], 'tl_hit': hit,
                                                    'tl_best': tl_best, 'scs_best': scs_best}
        print()
    js = f'runs/{P}tl_table.json'
    json.dump(out, open(js, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print(f'已存 {js}')


if __name__ == '__main__':
    main()
