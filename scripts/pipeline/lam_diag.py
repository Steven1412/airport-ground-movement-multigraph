# -*- coding: utf-8 -*-
r"""
lam_diag.py —— (2026-10-03) 拆开看: 某个权重下我们(3c 或 3c+DP)比 NAMOA* 多花的钱, 差在路线还是差在路线以外
    python scripts/pipeline/lam_diag.py --ws 0,500,1000 --cells 2884_0.8,...,3400_1.3

逐架配对(只比两边都排完的飞机), 成本 = λ·时间 + (1-λ)·油(该权重自己的):
  · 路线相同(经过的边集合相同) / 不同 的飞机各贡献多少差额
  · 路线不同的那些: 我们的路比对方长还是短(边长总和)、时间差 / 油差
  · 出发 / 到达、各密度、差额最集中的 10% 飞机
我们: runs/tl11_ord/m2/R3c_ind_w<T>_ew<T>_<格>.json(原 3c), runs/dpost11/R3c_w<T>_dp10_<格>.json(3c + DP mc=10)
NAMOA*: 完整图 runs/tlfg_w<T>_<格>(λ=0.5 用 runs/t8fg_<格>), 缩减图 runs/tlm1_w<T>_<格>; 路线读 all_batches_paths.pkl。只读, 不改任何文件。
"""
import argparse
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table8 as T8                                    # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)
from segment_model import SegmentModel                 # noqa: E402


def tg(v):
    return f'w{int(v):03d}'


def load_ours(p):
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8'))['aircraft']
    return {str(i): (float(v['time']), float(v['fuel']), frozenset(str(e) for e in v.get('eids', [])))
            for i, v in d.items() if 'time' in v and v.get('eids')}


def load_namoa(d):
    if not os.path.exists(f'{d}/all_aircraft_costs.json') or not os.path.exists(f'{d}/all_batches_paths.pkl'):
        return None
    c = json.load(open(f'{d}/all_aircraft_costs.json', encoding='utf-8'))
    P = pickle.load(open(f'{d}/all_batches_paths.pkl', 'rb'))
    out = {}
    for i, v in c.items():
        path = P.get(i) or P.get(str(i))
        if path is None:
            continue
        es = frozenset(str(eid) for seg in path for eid in seg[2]['et'])
        out[str(i)] = (float(v['time']), float(v['fuel']), es)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--ws', default='0,500,1000')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--src_dir', default='runs/tl11_ord/m2')
    ap.add_argument('--dp_dir', default='runs/dpost11')
    a = ap.parse_args()
    P = a.prefix
    sm = SegmentModel()
    elen = {str(e[0]): float(e[4]) for e in sm.edges}
    cells = [tuple(c.split('_')) for c in a.cells.split(',')]
    typ = {}
    for (b, f) in cells:
        sc = json.load(open(T8.scen_path(b, f), encoding='utf-8'))
        for bt in sc['batches']:
            for x in bt:
                typ[(b, f, str(x['id']))] = x['acr_line_s'].split(';')[2] if 'acr_line_s' in x else '?'
    for v in [int(x) for x in a.ws.split(',')]:
        lam = v / 1000.0
        T = tg(v)
        for ours_name, ours_pat in (('3c', f'{a.src_dir}/R3c_ind_{T}_e{T}_{{b}}_{{f}}.json'), ('3c+DP10', f'{a.dp_dir}/R3c_{T}_dp10_{{b}}_{{f}}.json')):
            for ref_name, ref_pat in (('完整图', (f'runs/{P}t8fg_{{b}}_{{f}}' if v == 500 else f'runs/{P}tlfg_{T}_{{b}}_{{f}}')),
                                      ('缩减图', f'runs/{P}tlm1_{T}_{{b}}_{{f}}')):
                rows = []
                for (b, f) in cells:
                    o = load_ours(ours_pat.format(b=b, f=f))
                    r = load_namoa(ref_pat.format(b=b, f=f))
                    if not o or not r:
                        continue
                    for i in set(o) & set(r):
                        co = lam * o[i][0] + (1 - lam) * o[i][1]
                        cr = lam * r[i][0] + (1 - lam) * r[i][1]
                        lo = sum(elen.get(e, 0.0) for e in o[i][2])
                        lr = sum(elen.get(e, 0.0) for e in r[i][2])
                        rows.append(dict(cell=f'{b}_{f}', fac=f, id=i, d=co - cr, cr=cr, same=o[i][2] == r[i][2],
                                         dt=o[i][0] - r[i][0], df=o[i][1] - r[i][1], dl=lo - lr, typ=typ.get((b, f, i), '?')))
                if not rows:
                    print(f'\nλ={lam:.1f} {ours_name} vs NAMOA* {ref_name}: 没有可比的数据')
                    continue
                base = sum(x['cr'] for x in rows)
                tot = sum(x['d'] for x in rows)
                print(f'\n######## λ={lam:.1f}  {ours_name} vs NAMOA* {ref_name}: {len(rows)} 架, 合计多花 {tot:+.1f} ({100 * tot / base:+.2f}%) ########')
                for lab, sel in (('路线相同', lambda x: x['same']), ('路线不同', lambda x: not x['same'])):
                    rs = [x for x in rows if sel(x)]
                    if not rs:
                        continue
                    s = sum(x['d'] for x in rs)
                    extra = ''
                    if lab == '路线不同':
                        longer = sum(1 for x in rs if x['dl'] > 1)
                        shorter = sum(1 for x in rs if x['dl'] < -1)
                        extra = (f' | 我们的路更长 {longer} 架 / 更短 {shorter} 架, 边长差中位 {sorted(x["dl"] for x in rs)[len(rs) // 2]:+.0f} m'
                                 f' | 时间差合计 {sum(x["dt"] for x in rs):+.0f} s, 油差合计 {sum(x["df"] for x in rs):+.0f} kg')
                    else:
                        extra = f' | 时间差合计 {sum(x["dt"] for x in rs):+.0f} s, 油差合计 {sum(x["df"] for x in rs):+.0f} kg'
                    print(f'  {lab}: {len(rs)} 架({100 * len(rs) / len(rows):.0f}%), 差额 {s:+.1f}(占 {100 * s / tot if tot else 0:.0f}%){extra}')
                for lab in sorted({x['typ'] for x in rows}):
                    rs = [x for x in rows if x['typ'] == lab]
                    print(f'  {lab}: {len(rs)} 架, 差额 {sum(x["d"] for x in rs):+.1f} ({100 * sum(x["d"] for x in rs) / sum(x["cr"] for x in rs):+.2f}%)')
                for fac in sorted({x['fac'] for x in rows}, key=float):
                    rs = [x for x in rows if x['fac'] == fac]
                    print(f'  密度 {fac}: 差额 {sum(x["d"] for x in rs):+.1f} ({100 * sum(x["d"] for x in rs) / sum(x["cr"] for x in rs):+.2f}%)')
                ds = sorted((x['d'] for x in rows), reverse=True)
                k = max(len(ds) // 10, 1)
                print(f'  差额最大的 10% 飞机合计 {sum(ds[:k]):+.1f}, 其余 90% 合计 {sum(ds[k:]):+.1f}; 我们更贵的 {sum(1 for x in ds if x > 0.05)} 架 / 更便宜 {sum(1 for x in ds if x < -0.05)} 架')


if __name__ == '__main__':
    main()
