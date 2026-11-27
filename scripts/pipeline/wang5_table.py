# -*- coding: utf-8 -*-
r"""
wang5_table.py —— (2026-10-15) 导师 5 条意见 + 审稿意见的出表(只读, 不改任何已有文件)
    python scripts/pipeline/wang5_table.py --ws 0,100,...,1000 --cells 2884_0.8,...,3400_1.3

① 显著性(导师第 4 条): 以"批"(10 架)为单位, 每个权重 λ、每个方法 vs 完整图 NAMOA*(mc=2), 并排给出:
     总差% [95% CI: 按批重抽样, 在每个场景内分层]
     Wilcoxon 符号秩(逐批配对的相对差, 双侧; 同一方法的 11 个权重做 Holm 校正)  <- 配对检验, 建议当主检验
     更便宜 / 相同 / 更贵 的批数
     两样本 KS(两边各自的逐批总成本, 不配对)                                    <- 导师建议的检验, 照列
   方法: 只路由 R / R+N+O / +DP2 / +DP10 / +DP标准; NAMOA*+DP2/10/标准; NAMOA* 完整图 mc=1; STGT+NAMOA* mc=2 / mc=1
② 同等配置(审稿意见: DP 只给了我们): 我们 R+N+O+DPk vs NAMOA*+DPk, k = 2 / 10 / 标准
③ 路由器训练(导师第 5 条): fgrt full 版训练日志里各权重的最好 val 损失 / 段命中 / 剖面命中 / 轮数
成本 = λ·时间 + (1-λ)·油。只比两边都排出来的飞机。
文件: 我们 runs/fgrt_full_ord/R3_w<T>_<格>.json, R3cNS_w<T>[_dp<m>]_<格>.json, runs/wang5_ndp/O_w<T>_dp0_<格>.json(+DP标准)
      NAMOA* 完整图 mc=2 runs/tlfg_w<T>_<格>(λ=0.5: runs/t8fg_<格>), mc=1 runs/fgm1_w<T>_<格>
      STGT+NAMOA* mc=2 runs/tlm1_w<T>_<格>, mc=1 runs/rdm1_w<T>_<格>; NAMOA*+DP runs/wang5_ndp/N_w<T>_dp<m>_<格>.json
"""
import argparse
import glob
import os
import re
import sys

import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table8 as T8                                    # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)
from lam_diag import load_ours                         # noqa: E402
from tl11_table import load_m1                         # noqa: E402

EPS = 1e-9


# HPC 的 taxi 环境不保证有 scipy -> 两个检验用 numpy 自己实现(正态/渐近近似, 批数几十~两百足够); 本地已和 scipy 对拍
def wilcoxon_p(x):
    """Wilcoxon 符号秩, 双侧; x = 去掉 0 之后的配对差。正态近似 + 并列校正 + 连续性校正(= scipy method='approx', correction=True)。"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return 1.0
    a = np.abs(x)
    order = a.argsort(kind='mergesort')
    sa = a[order]
    r = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    ranks = np.empty(n)
    ranks[order] = r
    w = ranks[x > 0].sum()
    mu = n * (n + 1) / 4.0
    _u, cnt = np.unique(sa, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (cnt ** 3 - cnt).sum() / 48.0
    if var <= 0:
        return 1.0
    d = w - mu
    z = (d - 0.5 * np.sign(d)) / math.sqrt(var)
    return float(min(1.0, math.erfc(abs(z) / math.sqrt(2.0))))


try:
    from scipy.stats import ks_2samp as _ks2
    KS_IMPL = 'scipy ks_2samp'
except ImportError:                                    # HPC 没 scipy: 用下面的渐近公式(本地对拍: 批数 5~230 时 p 差 < 0.04)
    _ks2 = None
    KS_IMPL = '渐近公式(无 scipy)'


def ks2_p(x, y):
    """两样本 Kolmogorov-Smirnov, 双侧。有 scipy 用 scipy; 否则渐近 p(Numerical Recipes 的 Kolmogorov 级数)。"""
    if _ks2 is not None and len(x) and len(y):
        return float(_ks2(x, y).pvalue)
    x, y = np.sort(np.asarray(x, float)), np.sort(np.asarray(y, float))
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 1.0
    allv = np.concatenate([x, y])
    d = float(np.max(np.abs(np.searchsorted(x, allv, side='right') / n1 - np.searchsorted(y, allv, side='right') / n2)))
    en = math.sqrt(n1 * n2 / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 1e-3:
        return 1.0
    s = sum((-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam) for k in range(1, 101))
    return float(min(1.0, max(0.0, 2.0 * s)))


def perm_p(d, n_perm=20000, seed=0):
    """配对置换检验(逐批符号翻转), 双侧; d = 每批(方法 - 参照)的成本差(绝对值, 不是比例)。
    检验统计量 = 差值之和 = 总差, 所以它和"总成本是否不同"是同一个问题(Wilcoxon 看的是典型的一批, 分布偏斜时两者会不一致)。"""
    d = np.asarray(d, dtype=float)
    if len(d) < 2 or not np.any(np.abs(d) > EPS):
        return 1.0
    t0 = abs(d.sum())
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm // 2000):
        s = rng.choice((-1.0, 1.0), size=(2000, len(d)))
        hits += int((np.abs(s @ d) >= t0 - 1e-9).sum())
    return (1 + hits) / (1 + (n_perm // 2000) * 2000)


def wilcoxon_dir(x):
    """符号秩的方向: -1 = 典型的一批更便宜, +1 = 更贵(按正负两边的秩和比)。"""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return 0
    a = np.abs(x)
    order = a.argsort(kind='mergesort')
    ranks = np.empty(len(x))
    sa = a[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    w = ranks[x > 0].sum() - ranks[x < 0].sum()
    return 1 if w > 0 else (-1 if w < 0 else 0)


def tg(v):
    return f'w{int(v):03d}'


def arms_of(P, v):
    """名字 -> (种类, 路径模板)。种类 ours = order_search_batch / dp_post 的 json; m1 = 方法一产物目录。"""
    T = tg(v)
    o = f'runs/{P}fgrt_full_ord'
    d = f'runs/{P}wang5_ndp'
    return {
        'R 只路由': ('ours', f'{o}/R3_{T}_{{b}}_{{f}}.json'),
        'R+N+O': ('ours', f'{o}/R3cNS_{T}_{{b}}_{{f}}.json'),
        'R+N+O+DP2': ('ours', f'{o}/R3cNS_{T}_dp2_{{b}}_{{f}}.json'),
        'R+N+O+DP10': ('ours', f'{o}/R3cNS_{T}_dp10_{{b}}_{{f}}.json'),
        'R+N+O+DP标准': ('ours', f'{d}/O_{T}_dp0_{{b}}_{{f}}.json'),
        'NAMOA*+DP2': ('ours', f'{d}/N_{T}_dp2_{{b}}_{{f}}.json'),
        'NAMOA*+DP10': ('ours', f'{d}/N_{T}_dp10_{{b}}_{{f}}.json'),
        'NAMOA*+DP标准': ('ours', f'{d}/N_{T}_dp0_{{b}}_{{f}}.json'),
        'NAMOA* mc=1': ('m1', f'runs/{P}fgm1_{T}_{{b}}_{{f}}'),
        'STGT+NAMOA* mc=2': ('m1', f'runs/{P}tlm1_{T}_{{b}}_{{f}}'),
        'STGT+NAMOA* mc=1': ('m1', f'runs/{P}rdm1_{T}_{{b}}_{{f}}'),
    }


def ref_dir(P, v, b, f):
    """完整图 NAMOA* mc=2。λ=0.5: 主表一直用的 t8fg; 没有(或没跑完)时用本轮补跑的 tlfg_w500(同命令)。"""
    if int(v) == 500:
        d = f'runs/{P}t8fg_{b}_{f}'
        return d if os.path.exists(f'{d}/summary.json') else f'runs/{P}tlfg_w500_{b}_{f}'
    return f'runs/{P}tlfg_{tg(v)}_{b}_{f}'


def load_arm(kind, pat, cells):
    """-> {(b, f, id): (time, fuel)}, 有数据的格数。"""
    out, n = {}, 0
    for (b, f) in cells:
        p = pat.format(b=b, f=f)
        if kind == 'ours':
            r = load_ours(p)
            r = {i: (x[0], x[1]) for i, x in r.items()} if r else None
        else:
            m = load_m1(p)
            r = m[0] if m else None
        if not r:
            continue
        n += 1
        for i, x in r.items():
            out[(b, f, str(i))] = x
    return out, n


def holm(ps):
    """ps: {key: p} -> {key: Holm 校正后的 p}。"""
    ks = sorted(ps, key=lambda k: ps[k])
    m = len(ks)
    adj, run = {}, 0.0
    for j, k in enumerate(ks):
        run = max(run, min(1.0, (m - j) * ps[k]))
        adj[k] = run
    return adj


def compare(ref, dat, lam, bms, n_boot=2000, seed=0):
    """逐批配对。-> dict 或 None(没有共同飞机)。"""
    ks = set(ref) & set(dat)
    if not ks:
        return None
    cost = lambda x: lam * x[0] + (1 - lam) * x[1]      # noqa: E731
    rt, at = {}, {}
    for k in ks:
        bk = (k[0], k[1], bms[(k[0], k[1])].get(k[2], -1))
        rt[bk] = rt.get(bk, 0.0) + cost(ref[k])
        at[bk] = at.get(bk, 0.0) + cost(dat[k])
    keys = sorted(rt)
    r = np.array([rt[k] for k in keys])
    a = np.array([at[k] for k in keys])
    tot = 100.0 * (a.sum() - r.sum()) / r.sum()
    rel = (a - r) / np.maximum(r, EPS)
    # CI: 每个场景内按批重抽样(场景之间不混), 2000 次
    cell_ix = {}
    for j, k in enumerate(keys):
        cell_ix.setdefault((k[0], k[1]), []).append(j)
    groups = [np.array(v) for v in cell_ix.values()]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        ix = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        boots.append(100.0 * (a[ix].sum() - r[ix].sum()) / r[ix].sum())
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    nz = rel[np.abs(rel) > EPS]
    p_w = wilcoxon_p(nz)                                # 不同的批不到 2 个 -> 1.0(没有证据)
    p_ks = ks2_p(r, a)
    p_perm = perm_p(a - r)
    return {'n_ac': len(ks), 'n_b': len(keys), 'tot': float(tot), 'ci': (lo, hi), 'p_w': p_w, 'p_ks': p_ks,
            'p_perm': p_perm, 'w_dir': wilcoxon_dir(nz),
            'lo': int((rel < -EPS).sum()), 'eq': int((np.abs(rel) <= EPS).sum()), 'hi': int((rel > EPS).sum())}


def block(title, rows, note=''):
    """rows: [(λ, 名字, res)] 同一个名字的各权重一起 Holm。"""
    print(f'\n=== {title} ===')
    if note:
        print(f'  {note}')
    names = []
    for _l, nm, _r in rows:
        if nm not in names:
            names.append(nm)
    for nm in names:
        rr = [(lam, res) for lam, n2, res in rows if n2 == nm and res]
        if not rr:
            continue
        adj = holm({lam: res['p_perm'] for lam, res in rr})          # 主检验: 置换检验(总差), Holm
        adjw = holm({lam: res['p_w'] for lam, res in rr})
        print(f'--- {nm} ---')
        print(f'    {"λ":>4}{"架数":>7}{"批数":>6}{"总差%":>9}{"[95% CI]":>18}{"置换 p(Holm)":>14}  '
              f'{"Wilcoxon p(Holm) 典型批":>24}{"便宜/同/贵 批":>14}{"KS p":>8}')
        sig_lo = sig_hi = ks_sig = ci_sig = w_lo = w_hi = 0
        for lam, res in rr:
            pa, pw = adj[lam], adjw[lam]
            mark = '*' if pa < 0.05 else ' '
            if pa < 0.05:
                sig_lo += res['tot'] < 0
                sig_hi += res['tot'] > 0
            if pw < 0.05:
                w_lo += res['w_dir'] < 0
                w_hi += res['w_dir'] > 0
            wd = {-1: '便宜', 1: '更贵', 0: '—'}[res['w_dir']] if pw < 0.05 else '—'
            ks_sig += res['p_ks'] < 0.05
            ci_sig += res['ci'][1] < 0 or res['ci'][0] > 0
            print(f'    {lam:>4.1f}{res["n_ac"]:>7}{res["n_b"]:>6}{res["tot"]:>+9.2f}'
                  f'  [{res["ci"][0]:+.2f},{res["ci"][1]:+.2f}]{pa:>12.2g}{mark}  '
                  f'{res["p_w"]:>10.2g}{pw:>8.2g} {wd:<4}  '
                  f'{res["lo"]:>4}/{res["eq"]:>3}/{res["hi"]:<4}{res["p_ks"]:>9.2g}')
        print(f'    小结({len(rr)} 个权重): 总成本(置换检验+Holm) 显著更便宜 {sig_lo} / 显著更贵 {sig_hi}; '
              f'典型批(Wilcoxon+Holm) 更便宜 {w_lo} / 更贵 {w_hi}; CI 不含 0 的 {ci_sig}; KS 显著的 {ks_sig}')


def train_logs(P, ws):
    print('\n=== ③ 路由器训练(fgrt full 版, 每权重从零训): 最好 checkpoint 的验证指标 ===')
    print('  注意: val 损失的绝对值跨权重不完全可比(每个权重的候选/标签不同); 段命中 = 第一选择和 NAMOA* 同一段的比例')
    print(f'    {"λ":>4}{"轮数":>6}{"训练前 val":>12}{"最好 val":>10}{"段命中":>9}{"剖面命中":>10}')
    pat = re.compile(r'ep\s+(\d+)/\d+: .*val损失 ([\d.]+)\s+段命中\s+([\d.]+)%\s+剖面命中\s+([\d.]+)%(.*)')
    for v in ws:
        fs = glob.glob(f'runs/{P}fgrt_logs/train_full_{tg(v)}.log')
        if not fs:
            print(f'    {v / 1000:>4.1f}  缺日志')
            continue
        ep, best, l0 = 0, None, None
        for line in open(fs[0], encoding='utf-8', errors='replace'):
            m0 = re.search(r'训练前: val损失 ([\d.]+)', line)
            if m0:
                l0 = float(m0.group(1))
            m = pat.search(line)
            if m:
                ep = int(m.group(1))
                if '存' in m.group(5):
                    best = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
        if best is None:
            print(f'    {v / 1000:>4.1f}  日志里没有存过的 checkpoint')
            continue
        print(f'    {v / 1000:>4.1f}{ep:>6}{(l0 if l0 is not None else float("nan")):>12.4f}{best[0]:>10.4f}'
              f'{best[1]:>8.1f}%{best[2]:>9.1f}%')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--ws', required=True)
    ap.add_argument('--cells', required=True)
    a = ap.parse_args()
    P = a.prefix
    ws = [int(x) for x in a.ws.split(',')]
    cells = [tuple(c.split('_')) for c in a.cells.split(',')]
    bms = {}
    for (b, f) in cells:
        bms[(b, f)] = {str(k): x for k, x in T8.batch_of(b, f)[0].items()}
    rows1, rows2 = [], []
    pairs = [('R+N+O+DP2', 'NAMOA*+DP2'), ('R+N+O+DP10', 'NAMOA*+DP10'), ('R+N+O+DP标准', 'NAMOA*+DP标准')]
    for v in ws:
        lam = v / 1000.0
        ref = {}
        nref = 0
        for (b, f) in cells:
            m = load_m1(ref_dir(P, v, b, f))
            if m:
                nref += 1
                for i, x in m[0].items():
                    ref[(b, f, str(i))] = x
        data = {}
        for nm, (kind, pat) in arms_of(P, v).items():
            d, n = load_arm(kind, pat, cells)
            if d:
                data[nm] = d
                if n < len(cells):
                    print(f'  [不全] λ={lam:.1f} {nm}: {n}/{len(cells)} 格')
        if nref < len(cells):
            print(f'  [不全] λ={lam:.1f} 完整图 NAMOA* mc=2 参照: {nref}/{len(cells)} 格')
        for nm, d in data.items():
            rows1.append((lam, nm, compare(ref, d, lam, bms) if ref else None))
        for ours, nam in pairs:
            if ours in data and nam in data:
                rows2.append((lam, f'{ours} vs {nam}', compare(data[nam], data[ours], lam, bms)))
    block('① 各方法 vs 完整图 NAMOA* mc=2(负 = 比 NAMOA* 便宜)', rows1,
          f'置换检验 = 逐批配对、检验总差(主检验, * = Holm 后 p<0.05); Wilcoxon = 逐批配对、看典型的一批(偏斜时可能和总差方向相反); '
          f'KS = 两边逐批总成本当两组独立样本(不配对, {KS_IMPL})')
    block('② 同等配置: 我们 vs NAMOA*, 两边都接同样的 DP(负 = 我们便宜)', rows2)
    train_logs(P, ws)


if __name__ == '__main__':
    main()
