# -*- coding: utf-8 -*-
r"""
exp2_table.py —— (2026-10-20) 10-15 组会定下的实验, 出表(只读, 不改任何已有文件)
    python scripts/pipeline/exp2_table.py --parts A,B,C,D,E

A 主实验(λ = 0, 0.5, 1): 各方法 vs 完整图 NAMOA* mc=2; 学习式基线(多智能体强化学习 / 贪心)也在 λ = 0, 0.5, 1 上
B 消融(λ = 0, 0.5, 1): 部件 {R, R+N, R+O, R+N+O} × DP {不加, mc=2, mc=10, 全部剖面}; 随机提名 / 随机对调对照
C 迁移学习: 四种训练方式在 11 个权重上 vs NAMOA*、训练轮数和时间、11 点前沿(超体积 / C-metric);
  λ=0.5 上同样训练量下的成本曲线(-> runs/exp2_curve.csv, 有 matplotlib 时另出 runs/exp2_curve.png)
D 每批飞机数(λ=0.5): 每批 5 / 10 / 15 / 20 架 vs NAMOA*(参照沿用每批 10 架的 NAMOA*: 逐架先到先服务, 不受分组影响)
E 计时(λ = 0, 0.5, 1; 每段前若干批; 最多几个任务同时跑): 每架毫秒, 每批 中位 / 95 分位 / 最慢
统计口径同 wang5_table.py: 以批为单位, Wilcoxon 符号秩(配对) + Holm, 场景内分层的批 bootstrap 95% CI, 胜/平/负批数, KS(不配对)。
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table8 as T8                                    # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)
import wang5_table as W5                               # noqa: E402
from tl11_table import load_m1                         # noqa: E402

TG = W5.tg


def load_json_ac(p, need_eids=True):
    """order_search / dp_post / marl_t8 的输出 -> ({id: (time, fuel)}, 冲突对数, 文件里总架数, wall 秒) 或 None。"""
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8'))
    A = d['aircraft']
    per = {str(i): (float(v['time']), float(v['fuel'])) for i, v in A.items()
           if 'time' in v and (v.get('eids') or not need_eids)}
    itv = [(str(i), e, a, b) for i, v in A.items() if 'time' in v for (e, a, b) in v.get('segs', [])]
    return per, (T8.conflicts(itv) if itv else 0), len(A), float(d.get('wall', 0.0))


def gather(pat, cells, kind='ours'):
    """-> ({(b,f,id): (t,f)}, 冲突合计, 排进/总数, wall 合计, 有数据的格数)。kind: ours / marl / m1。"""
    out, conf, n_ok, n_all, wall, n = {}, 0, 0, 0, 0.0, 0
    for (b, f) in cells:
        p = pat.format(b=b, f=f)
        if kind == 'm1':
            m = load_m1(p)
            if not m:
                continue
            per, c, tot, w = m[0], 0, m[2], m[1]
        else:
            r = load_json_ac(p, need_eids=(kind == 'ours'))
            if not r:
                continue
            per, c, tot, w = r
        n += 1
        conf += c
        n_ok += len(per)
        n_all += tot
        wall += w
        for i, x in per.items():
            out[(b, f, str(i))] = x
    return out, conf, (n_ok, n_all), wall, n


def ref_of(P, v, cells):
    ref = {}
    for (b, f) in cells:
        m = load_m1(W5.ref_dir(P, v, b, f))
        if m:
            for i, x in m[0].items():
                ref[(b, f, str(i))] = x
    return ref


def bms_of(cells):
    return {(b, f): {str(k): x for k, x in T8.batch_of(b, f)[0].items()} for (b, f) in cells}


def stgt2_pat(P, v, cells):
    """STGT+NAMOA* mc=2 的参照目录。λ=0.5 没有 tlm1_w500: 当时直接用了 run_stgtw.sh 的 t8m1_w500
    (rolling_horizon_m1_dens --mc 2 --pref 0.5,0.5 --seconds --fix_adjust --fix_lock --stgt_tag w500,
    和 run_tl11.sh 的 tlm1_<T> 是同一条命令)。tlm1 有就用 tlm1。"""
    pat = f'runs/{P}tlm1_{TG(v)}_{{b}}_{{f}}'
    if v == 500 and not any(os.path.isdir(pat.format(b=b, f=f)) for (b, f) in cells):
        pat = f'runs/{P}t8m1_w500_{{b}}_{{f}}'
    return pat


def fmt(res, padj=None):
    if not res:
        return '缺'
    p = res['p_perm'] if padj is None else padj           # 主检验: 置换检验(总差)
    star = '*' if p < 0.05 else ' '
    return f'{res["tot"]:+6.2f}% [{res["ci"][0]:+.2f},{res["ci"][1]:+.2f}] p={p:.2g}{star}'


# ------------------------------------------------------------------ A 主实验
def part_A(P, cells, bms, ws):
    print('\n=== A 主实验: 各方法 vs 完整图 NAMOA* mc=2(负 = 比 NAMOA* 便宜; p = 配对置换检验(总差), 同一方法的 3 个权重 Holm 校正, * = p<0.05) ===')
    arms = lambda v: {                                                              # noqa: E731
        'R+N+O': ('ours', f'runs/{P}fgrt_full_ord/R3cNS_{TG(v)}_{{b}}_{{f}}.json'),
        'R+N+O+DP2': ('ours', f'runs/{P}fgrt_full_ord/R3cNS_{TG(v)}_dp2_{{b}}_{{f}}.json'),
        'R+N+O+DP10': ('ours', f'runs/{P}fgrt_full_ord/R3cNS_{TG(v)}_dp10_{{b}}_{{f}}.json'),
        'R+N+O+DP全部': ('ours', f'runs/{P}wang5_ndp/O_{TG(v)}_dp0_{{b}}_{{f}}.json'),
        'NAMOA* mc=1': ('m1', f'runs/{P}fgm1_{TG(v)}_{{b}}_{{f}}'),
        'STGT+NAMOA* mc=2': ('m1', stgt2_pat(P, v, cells)),
        'STGT+NAMOA* mc=1': ('m1', f'runs/{P}rdm1_{TG(v)}_{{b}}_{{f}}'),
        '多智能体强化学习': ('marl', (f'runs/{P}t8marl/{{b}}_{{f}}.json' if v == 500
                              else f'runs/{P}exp2_marl_{TG(v)}/{{b}}_{{f}}.json')),
        '贪心策略': ('marl', (f'runs/{P}t8marl_greedy/{{b}}_{{f}}.json' if v == 500
                          else f'runs/{P}exp2_greedy_{TG(v)}/{{b}}_{{f}}.json')),
    }
    rows = {}
    for v in ws:
        lam = v / 1000.0
        ref = ref_of(P, v, cells)
        for nm, (kind, pat) in arms(v).items():
            d, conf, (ok, tot), _w, n = gather(pat, cells, kind)
            res = W5.compare(ref, d, lam, bms) if (ref and d) else None
            rows.setdefault(nm, []).append((lam, res, conf if kind != 'm1' else None, ok, tot, n))
    for nm, rr in rows.items():
        adj = W5.holm({lam: r['p_perm'] for lam, r, *_ in rr if r})
        print(f'--- {nm} ---')
        for lam, r, conf, ok, tot, n in rr:
            extra = f'  排进 {ok}/{tot}' + (f'  冲突 {conf}' if conf is not None else '') + (f'  [只有 {n}/{len(cells)} 格]' if n < len(cells) else '')
            win = (f'  胜/平/负批 {r["lo"]}/{r["eq"]}/{r["hi"]}  Wilcoxon p={r["p_w"]:.2g}'
                   f'({"典型批更便宜" if r["w_dir"] < 0 else "典型批更贵"})  KS p={r["p_ks"]:.2g}') if r else ''
            print(f'    λ={lam:.1f}  {fmt(r, adj.get(lam))}{win}{extra}')


# ------------------------------------------------------------------ B 消融
ABL_ROWS = [('R', 'R'), ('R+N', 'RN'), ('R+O', 'RO'), ('R+N+O', 'RNO')]
ABL_DPS = [('不加', None), ('DP2', '2'), ('DP10', '10'), ('DP全部', '0')]


def abl_path(P, key, T, dp):
    if key == 'R':
        base = f'runs/{P}fgrt_full_ord/R3_{T}'
        return base + '_{b}_{f}.json' if dp is None else f'runs/{P}exp2_abl/R_{T}_dp{dp}_{{b}}_{{f}}.json'
    if key == 'RNO':
        if dp is None:
            return f'runs/{P}fgrt_full_ord/R3cNS_{T}_{{b}}_{{f}}.json'
        if dp == '0':
            return f'runs/{P}wang5_ndp/O_{T}_dp0_{{b}}_{{f}}.json'
        return f'runs/{P}fgrt_full_ord/R3cNS_{T}_dp{dp}_{{b}}_{{f}}.json'
    return f'runs/{P}exp2_abl/{key}_{T}' + ('' if dp is None else f'_dp{dp}') + '_{b}_{f}.json'


def part_B(P, cells, bms, ws):
    print('\n=== B 消融: 各配置 vs 完整图 NAMOA* mc=2(负 = 比 NAMOA* 便宜; * = 配对置换检验 p<0.05(未校正); 毫秒/架 = 并行跑时的参考值, 干净计时见 E) ===')
    for v in ws:
        lam, T = v / 1000.0, TG(v)
        ref = ref_of(P, v, cells)
        print(f'--- λ={lam:.1f} ---')
        print(f'    {"":8}' + ''.join(f'{h:>21}' for h, _ in ABL_DPS) + '   (差值%, * = 置换检验 p<0.05; 毫秒/架)')
        data = {}
        for nm, key in ABL_ROWS:
            line = f'    {nm:8}'
            for h, dp in ABL_DPS:
                d, _c, (ok, tot), wall, n = gather(abl_path(P, key, T, dp), cells)
                data[(key, dp)] = d
                r = W5.compare(ref, d, lam, bms) if (ref and d) else None
                ms = f' {1000 * wall / max(ok, 1):6.0f}ms' if d else ''
                cell = f'{r["tot"]:+6.2f}%{"*" if r["p_perm"] < 0.05 else " "}' if r else '缺'
                line += f'{cell:>12}{ms:>9}'
            print(line)
        for nm, key in (('R+随机N+O', 'RNrO'), ('R+N+随机O', 'RNOr')):
            d, _c, (ok, tot), wall, n = gather(abl_path(P, key, T, None), cells)
            r_ref = W5.compare(ref, d, lam, bms) if (ref and d) else None
            r_vs = W5.compare(data.get(('RNO', None)) or {}, d, lam, bms) if d else None
            print(f'    {nm:10} vs NAMOA*: {fmt(r_ref)}   vs 学出来的 R+N+O(正 = 随机更贵): {fmt(r_vs)}'
                  + (f'  [只有 {n}/{len(cells)} 格]' if d and n < len(cells) else ''))


# ------------------------------------------------------------------ C 迁移学习
SCHEMES = [('从零训', 'ind'), ('0→1', 'up'), ('1→0', 'dn'), ('两头往中间', 'bi')]


def tl_path(P, sch, v, dp=None):
    T = TG(v)
    sfx = '' if dp is None else f'_dp{dp}'
    if sch == 'bi':
        sch = 'up' if v <= 400 else 'dn'                 # 两头往中间 = 0~0.4 走 0→1 链, 0.5~1 走 1→0 链(训练逐位相同)
    if sch == 'ind' or (sch == 'up' and v == 0) or (sch == 'dn' and v == 1000):
        return f'runs/{P}fgrt_full_ord/R3cNS_{T}{sfx}_{{b}}_{{f}}.json'   # 链的起点就是从零训的那个
    return f'runs/{P}exp2_tl/ord/R3cNS_{sch}_{T}{sfx}_{{b}}_{{f}}.json'


def hv2(points, ref):
    """二维最小化的超体积(points 已归一化)。"""
    pts = sorted(p for p in points if p[0] < ref[0] and p[1] < ref[1])
    front, best = [], float('inf')
    for p in pts:
        if p[1] < best:
            front.append(p)
            best = p[1]
    hv, prev_x = 0.0, ref[0]
    for x, y in reversed(front):
        hv += (prev_x - x) * (ref[1] - y)
        prev_x = x
    return hv


def cmetric(A, B):
    """C(A, B) = B 里被 A 中某点弱支配的比例。"""
    if not B:
        return float('nan')
    dom = lambda a, b: a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])   # noqa: E731
    return sum(1 for b in B if any(dom(a, b) for a in A)) / len(B)


def part_C(P, cells, bms, ws, curve_w):
    print('\n=== C 迁移学习: R+N+O vs 完整图 NAMOA* mc=2, 11 个权重(负 = 比 NAMOA* 便宜; p = 配对置换检验(总差), 同一方式 11 个权重 Holm 校正) ===')
    refs = {v: ref_of(P, v, cells) for v in ws}
    res, pts = {}, {}
    for _nm, sch in SCHEMES:
        for v in ws:
            d, *_r = gather(tl_path(P, sch, v), cells)
            ref = refs[v]
            res[(sch, v)] = W5.compare(ref, d, v / 1000.0, bms) if (ref and d) else None
            ks = set(ref) & set(d)
            if ks:
                pts.setdefault(sch, []).append((sum(d[k][0] for k in ks), sum(d[k][1] for k in ks), v, len(ks)))
    for v in ws:
        ks = set(refs[v])
        if ks:
            pts.setdefault('namoa', []).append((sum(refs[v][k][0] for k in ks), sum(refs[v][k][1] for k in ks), v, len(ks)))
    print(f'    {"λ":>4}' + ''.join(f'{nm:>14}' for nm, _ in SCHEMES) + '   (差值%, * = Holm 后 p<0.05)')
    adj = {sch: W5.holm({v: res[(sch, v)]['p_perm'] for v in ws if res.get((sch, v))}) for _n, sch in SCHEMES}
    for v in ws:
        line = f'    {v / 1000:>4.1f}'
        for _nm, sch in SCHEMES:
            r = res.get((sch, v))
            cell = f'{r["tot"]:+6.2f}%{"*" if adj[sch].get(v, 1.0) < 0.05 else " "}' if r else '缺'
            line += f'{cell:>14}'
        print(line)
    for _nm, sch in SCHEMES:
        rr = [res[(sch, v)] for v in ws if res.get((sch, v))]
        if rr:
            sig = [(res[(sch, v)]['tot'], adj[sch][v]) for v in ws if res.get((sch, v))]
            print(f'    {_nm}: {len(rr)} 个权重, 平均 {np.mean([r["tot"] for r in rr]):+.2f}%; Holm 后显著更便宜 '
                  f'{sum(1 for t, p in sig if p < 0.05 and t < 0)} / 显著更贵 {sum(1 for t, p in sig if p < 0.05 and t > 0)}')
    # 前沿(每个权重 = 所有测试飞机的总时间、总油; 只比各方式和 NAMOA* 都排出来的飞机时会略有出入, 这里各用各的全部)
    if 'namoa' in pts:
        allp = [(p[0], p[1]) for k in pts for p in pts[k]]
        mx = (max(p[0] for p in allp), max(p[1] for p in allp))
        mn = (min(p[0] for p in allp), min(p[1] for p in allp))
        nz = lambda p: ((p[0] - mn[0]) / max(mx[0] - mn[0], 1e-9), (p[1] - mn[1]) / max(mx[1] - mn[1], 1e-9))   # noqa: E731
        F = {k: [nz(p) for p in v] for k, v in pts.items()}
        print('    11 点前沿(各权重的总时间 / 总油, 统一归一化, 参考点 (1.1, 1.1)):')
        print(f'      {"":12}{"超体积":>8}{"C(它, NAMOA*)":>16}{"C(NAMOA*, 它)":>16}{"点数":>6}')
        for nm, sch in [('NAMOA*', 'namoa')] + SCHEMES:
            if sch in F:
                print(f'      {nm:12}{hv2(F[sch], (1.1, 1.1)):>8.3f}{cmetric(F[sch], F["namoa"]):>16.2f}'
                      f'{cmetric(F["namoa"], F[sch]):>16.2f}{len(F[sch]):>6}')
    # 训练代价
    print('    训练代价(轮数; 秒 = 实际用时):')
    tt = {}
    tf = f'runs/{P}exp2_tl/times.tsv'
    if os.path.exists(tf):
        for line in open(tf, encoding='utf-8'):
            p = line.split()
            if len(p) >= 4:
                tt.setdefault(p[0], []).append((p[1], int(p[2]), float(p[3])))
    ind_ep = 0
    for v in ws:
        fs = glob.glob(f'runs/{P}fgrt_logs/train_full_{TG(v)}.log')
        if fs:
            ind_ep += sum(1 for line in open(fs[0], encoding='utf-8', errors='replace') if re.search(r'ep\s+\d+/\d+:', line))
    print(f'      从零训: 11 个网络共 {ind_ep} 轮(fgrt 日志; 实际用时那次没单独记)')
    for sch, nm in (('up', '0→1'), ('dn', '1→0')):
        if sch in tt:
            print(f'      {nm}: 迁移 {len(tt[sch])} 步, 共 {sum(x[1] for x in tt[sch])} 轮, {sum(x[2] for x in tt[sch]) / 3600:.1f} 小时(串行链)')
    if 'up' in tt and 'dn' in tt:
        up4 = [x for x in tt['up'] if int(x[0][1:]) <= 400]
        dn5 = [x for x in tt['dn'] if int(x[0][1:]) >= 500]
        print(f'      两头往中间: 0→0.4 共 {sum(x[1] for x in up4)} 轮 + 1→0.5 共 {sum(x[1] for x in dn5)} 轮, 两条链同时跑, '
              f'等待 ≈ {max(sum(x[2] for x in up4), sum(x[2] for x in dn5)) / 3600:.1f} 小时(另加两个起点各从零训一次)')
    part_C_curve(P, curve_w)


def part_C_curve(P, w):
    print(f'\n=== C 迁移学习曲线: λ={w / 1000:.1f}, 同样的训练量, 中途模型只用路由器排验证时段 2400(1.0×) ===')
    base = f'runs/{P}exp2_tl/curve_eval'
    arms = [('从零训', 'scratch'), (f'从 λ={(w - 100) / 1000:.1f} 迁移(0→1)', 'up'), (f'从 λ={(w + 100) / 1000:.1f} 迁移(1→0, 两头往中间同此)', 'dn')]
    lam = w / 1000.0
    rows = []
    for nm, arm in arms:
        meta_p = f'runs/{P}exp2_tl/curve/{arm}/meta.json'
        if not os.path.exists(meta_p):
            print(f'    {nm}: 缺')
            continue
        nb = json.load(open(meta_p))['nb_per_epoch']
        for p in sorted(glob.glob(f'{base}/{arm}/ck_*.json')):
            m = re.search(r'ck_(\d+)_e(\d+)_b(\d+)\.json$', p)
            if not m:
                continue
            d = json.load(open(p, encoding='utf-8'))
            A = d['aircraft']
            ok = [v for v in A.values() if 'time' in v and v.get('eids')]
            first = sum(1 for v in ok if v.get('how') == 'greedy')
            c = np.mean([lam * v['time'] + (1 - lam) * v['fuel'] for v in ok]) if ok else float('nan')
            ep = int(m.group(2))
            x = 0.0 if ep == 0 else (ep - 1) + int(m.group(3)) / nb
            rows.append((arm, int(m.group(1)), x, c, len(ok), first, len(A)))
    if not rows:
        return
    out = f'runs/{P}exp2_curve.csv'
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write('arm,ck,epoch,cost_per_ac,n_routed,n_first_try,n_total\n')
        for r in rows:
            fh.write(f'{r[0]},{r[1]},{r[2]:.3f},{r[3]:.3f},{r[4]},{r[5]},{r[6]}\n')
    print(f'    全部点 -> {out}; 下面每个方式抽 ~8 个点:')
    for nm, arm in arms:
        rr = sorted([r for r in rows if r[0] == arm], key=lambda r: r[2])
        if not rr:
            continue
        pick = rr[::max(1, len(rr) // 8)]
        if pick[-1] is not rr[-1]:
            pick.append(rr[-1])
        print(f'    {nm}: ' + '  '.join(f'[第{r[2]:.1f}轮 成本{r[3]:.1f} 排进{r[4]}/{r[6]} 一次成{r[5]}]' for r in pick))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        for nm, arm in arms:
            rr = sorted([r for r in rows if r[0] == arm], key=lambda r: r[2])
            if rr:
                ax[0].plot([r[2] for r in rr], [r[3] for r in rr], label=nm)
                ax[1].plot([r[2] for r in rr], [r[4] for r in rr], label=nm)
        ax[0].set_ylabel('cost per aircraft')
        ax[1].set_ylabel('aircraft scheduled')
        ax[1].set_xlabel('training epochs')
        ax[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f'runs/{P}exp2_curve.png', dpi=150)
        print(f'    图 -> runs/{P}exp2_curve.png')
    except Exception as ex:                             # 没有 matplotlib 也不影响出表
        print(f'    (没画图: {ex})')


# ------------------------------------------------------------------ D 每批飞机数
def part_D(P, cells, bms, w, sizes):
    lam = w / 1000.0
    ref = ref_of(P, w, cells)
    print(f'\n=== D 每批飞机数: λ={lam:.1f}, R+N+O vs 完整图 NAMOA*(批 bootstrap 按原来每批 10 架分组; 毫秒/架 = 并行跑时的参考值) ===')
    for n in sizes:
        pat = (f'runs/{P}fgrt_full_ord/R3cNS_{TG(w)}_{{b}}_{{f}}.json' if n == 10
               else f'runs/{P}exp2_bsz/R3cNS_n{n}_{{b}}_{{f}}.json')
        d, _c, (ok, tot), wall, k = gather(pat, cells)
        r = W5.compare(ref, d, lam, bms) if (ref and d) else None
        print(f'    每批 {n:2d} 架: {fmt(r)}  排进 {ok}/{tot}  {1000 * wall / max(ok, 1):.0f} 毫秒/架'
              + (f'  [只有 {k}/{len(cells)} 格]' if d and k < len(cells) else ''))


# ------------------------------------------------------------------ E 计时
def part_E(P, cells, ws):
    print('\n=== E 计时: 每段前几批, 同一台机器(最多几个任务同时跑); 毫秒/架 = 合计用时 / 架数; 每批 = 中位 / 95 分位 / 最慢(秒) ===')
    q = lambda a, x: float(np.percentile(a, x)) if a else float('nan')     # noqa: E731
    for v in ws:
        T = TG(v)
        print(f'--- λ={v / 1000:.1f} ---')
        items = [('只用路由器', 'ours', f'runs/{P}exp2_tm/R_{T}_{{b}}_{{f}}.json'),
                 ('R+N+O', 'ours', f'runs/{P}exp2_tm/RNO_{T}_{{b}}_{{f}}.json'),
                 ('R+N+O+DP2', 'dp', f'runs/{P}exp2_tm/RNO_{T}_dp2_{{b}}_{{f}}.json'),
                 ('R+N+O+DP10', 'dp', f'runs/{P}exp2_tm/RNO_{T}_dp10_{{b}}_{{f}}.json'),
                 ('R+N+O+DP全部', 'dp', f'runs/{P}exp2_tm/RNO_{T}_dp0_{{b}}_{{f}}.json'),
                 ('NAMOA* 完整图 mc=1', 'm1', f'runs/{P}exp2tm_fm1_{T}_{{b}}_{{f}}'),
                 ('NAMOA* 完整图 mc=2', 'm1', f'runs/{P}exp2tm_fm2_{T}_{{b}}_{{f}}'),
                 ('STGT+NAMOA* mc=1', 'm1s', f'runs/{P}exp2tm_rm1_{T}_{{b}}_{{f}}'),
                 ('STGT+NAMOA* mc=2', 'm1s', f'runs/{P}exp2tm_rm2_{T}_{{b}}_{{f}}'),
                 ('多智能体强化学习', 'marl', f'runs/{P}exp2_tm/marl_{T}_{{b}}_{{f}}.json'),
                 ('贪心策略', 'marl', f'runs/{P}exp2_tm/greedy_{T}_{{b}}_{{f}}.json')]
        for nm, kind, pat in items:
            secs, per_b, n_ac, n_cell = 0.0, [], 0, 0
            for (b, f) in cells:
                p = pat.format(b=b, f=f)
                if kind in ('m1', 'm1s'):
                    if not os.path.exists(f'{p}/summary.json'):
                        continue
                    s = json.load(open(f'{p}/summary.json', encoding='utf-8'))
                    extra = (s['pipeline_s'] - s['sched_s']) if kind == 'm1s' else 0.0   # STGT 预测时间算进去
                    secs += s['sched_s'] + extra
                    nb = max(len(s.get('sched_per_batch', [])), 1)
                    per_b += [x + extra / nb for x in s.get('sched_per_batch', [])]
                    n_ac += int(s['n'])
                else:
                    if not os.path.exists(p):
                        continue
                    d = json.load(open(p, encoding='utf-8'))
                    if kind == 'dp':
                        secs += float(d.get('wall', 0.0))      # = 原评估(按架数折算) + DP 用时
                    else:
                        secs += float(d.get('wall', 0.0))
                        per_b += [float(r['sec']) for r in d.get('batches', []) if isinstance(r, dict) and 'sec' in r]
                    n_ac += len(d['aircraft'])
                n_cell += 1
            if not n_cell:
                print(f'    {nm:18} 缺')
                continue
            pb = f'{q(per_b, 50):7.1f}{q(per_b, 95):7.1f}{max(per_b):7.1f}' if per_b else '      —'
            print(f'    {nm:18}{1000 * secs / max(n_ac, 1):>9.0f} 毫秒/架  每批 {pb}  ({n_ac} 架, {n_cell} 格)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--parts', default='A,B,C,D,E')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--ws3', default='0,500,1000', help='A / B / E 用的权重')
    ap.add_argument('--ws11', default=','.join(str(v) for v in range(0, 1001, 100)), help='C 用的权重')
    ap.add_argument('--curve_w', type=int, default=500)
    ap.add_argument('--bsz_w', type=int, default=500)
    ap.add_argument('--sizes', default='5,10,15,20')
    a = ap.parse_args()
    P = a.prefix
    cells = [tuple(c.split('_')) for c in a.cells.split(',')]
    bms = bms_of(cells)
    ws3 = [int(x) for x in a.ws3.split(',')]
    ws11 = [int(x) for x in a.ws11.split(',')]
    parts = a.parts.split(',')
    if 'A' in parts:
        part_A(P, cells, bms, ws3)
    if 'B' in parts:
        part_B(P, cells, bms, ws3)
    if 'C' in parts:
        part_C(P, cells, bms, ws11, a.curve_w)
    if 'D' in parts:
        part_D(P, cells, bms, a.bsz_w, [int(x) for x in a.sizes.split(',')])
    if 'E' in parts:
        part_E(P, cells, ws3)


if __name__ == '__main__':
    main()
