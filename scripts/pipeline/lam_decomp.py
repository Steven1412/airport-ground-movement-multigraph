# -*- coding: utf-8 -*-
r"""
lam_decomp.py —— (2026-10-15) 导师第 5 条"λ=1 为什么更差": 把每个权重上我们和完整图 NAMOA* 的成本差拆开(只读)
    python scripts/pipeline/lam_decomp.py --ws 0,100,...,1000 --cells 2884_0.8,...,3400_1.3

对每个权重 λ、两档(只路由 R / R+N+O+DP2), 逐架和完整图 NAMOA*(mc=2)配对, 拆成:
  路线相同的飞机贡献多少差额 / 路线不同的飞机贡献多少(都以 NAMOA* 总成本的 % 表示, 两项相加 = 总差)
  路线不同的那些: 我们的路更短 / 更长的架数, 路长差中位数(m), 平均多转几次弯(相邻边方向变化 >= 30°, 按节点坐标算),
                  时间差合计(s), 油差合计(kg)
  到达 / 出发分开的总差%
已有线索(10-03 lam_diag, 旧路由器): λ=1 时差额全在路线不同的 14% 飞机上, 我们的路更短、更省油但更慢; λ=0 时路线不同几乎不产生差额。
这里把它扩到 11 个权重、换成最终路由器, 并加上转弯次数(检验"最快的路更长但更直, 路由器偏向短路"的猜测)。
文件: 我们 runs/fgrt_full_ord/R3_w<T>_<格>.json / R3cNS_w<T>_dp2_<格>.json(路线 = 'res' 的节点序列)
      NAMOA* runs/tlfg_w<T>_<格>(λ=0.5 优先 runs/tlfg_w500_<格>, 没有再用 runs/t8fg_<格>), 路线 = all_batches_paths.pkl 按进入时刻排的边
"""
import argparse
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table8 as T8                                    # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)
from segment_model import SegmentModel                 # noqa: E402
from teacher2_check import load_ref                    # noqa: E402


def tg(v):
    return f'w{int(v):03d}'


def ref_dir(P, v, b, f):
    if int(v) == 500:
        d = f'runs/{P}tlfg_w500_{b}_{f}'
        if os.path.exists(f'{d}/summary.json') and os.path.exists(f'{d}/all_batches_paths.pkl'):
            return d
        return f'runs/{P}t8fg_{b}_{f}'
    return f'runs/{P}tlfg_{tg(v)}_{b}_{f}'


class Geo:
    def __init__(self):
        sm = SegmentModel()
        self.e = {str(e[0]): (str(e[1]), str(e[2]), float(e[4])) for e in sm.edges}
        self.xy = {str(n[0]): (float(n[1]), float(n[2])) for n in sm.nodes}

    def length(self, eids):
        return sum(self.e[str(x)][2] for x in eids if str(x) in self.e)

    def nodes_from_edges(self, eids):
        """按顺序的边号 -> 节点序列(由相邻边的公共点定方向)。"""
        es = [self.e[str(x)] for x in eids if str(x) in self.e]
        if not es:
            return []
        if len(es) == 1:
            return [es[0][0], es[0][1]]
        a, b = es[0][0], es[0][1]
        seq = [a, b] if b in es[1][:2] else [b, a]
        for (u, v, _l) in es[1:]:
            seq.append(v if u == seq[-1] else u)
        return seq

    def turns(self, nodes, deg=30.0):
        pts = [self.xy[n] for n in nodes if n in self.xy]
        vs = []
        for p, q in zip(pts, pts[1:]):
            d = (q[0] - p[0], q[1] - p[1])
            if math.hypot(*d) > 1e-6:
                vs.append(d)
        n = 0
        for u, w in zip(vs, vs[1:]):
            c = (u[0] * w[0] + u[1] * w[1]) / (math.hypot(*u) * math.hypot(*w))
            if math.degrees(math.acos(max(-1.0, min(1.0, c)))) >= deg:
                n += 1
        return n


def load_ours_full(p):
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8'))['aircraft']
    out = {}
    for i, v in d.items():
        if 'time' not in v or not v.get('eids'):
            continue
        res = v.get('res') or []
        nodes = ([str(res[0][0])] + [str(r[1]) for r in res]) if res else None
        out[str(i)] = (float(v['time']), float(v['fuel']), [str(e) for e in v['eids']], nodes)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--ws', required=True)
    ap.add_argument('--cells', required=True)
    a = ap.parse_args()
    P = a.prefix
    cells = [tuple(c.split('_')) for c in a.cells.split(',')]
    typ = {}
    for (b, f) in cells:
        sc = json.load(open(T8.scen_path(b, f), encoding='utf-8'))
        for bt in sc['batches']:
            for x in bt:
                typ[(b, f, str(x['id']))] = x['acr_line_s'].split(';')[2] if 'acr_line_s' in x else '?'
    G = Geo()
    arms = {'R 只路由': 'R3_{T}_{b}_{f}.json', 'R+N+O+DP2': 'R3cNS_{T}_dp2_{b}_{f}.json'}
    print('=== λ 拆解: 我们 vs 完整图 NAMOA* mc=2(负 = 我们便宜; 拆项以 NAMOA* 总成本的 % 表示) ===')
    print(f'  {"λ":>4} {"档":<11}{"架数":>6}{"总差%":>8}{"路线不同":>9}{"同路线项":>9}{"异路线项":>9}  '
          f'{"异路线: 短/长":>12}{"路长差中位m":>12}{"多转弯/架":>10}{"时间差s":>10}{"油差kg":>9}{"到达%":>8}{"出发%":>8}')
    for v in [int(x) for x in a.ws.split(',')]:
        lam = v / 1000.0
        T = tg(v)
        ref = {}
        miss = []
        for (b, f) in cells:
            d = ref_dir(P, v, b, f)
            if not (os.path.exists(f'{d}/summary.json') and os.path.exists(f'{d}/all_batches_paths.pkl')):
                miss.append(f'{b}_{f}')
                continue
            cost, route = load_ref(d)
            for i in route:
                if i in cost and route[i]:
                    ref[(b, f, i)] = (cost[i][0], cost[i][1], route[i])
        if miss:
            print(f'  {lam:>4.1f}  [NAMOA* 参照缺路线/没跑完的格: {",".join(miss)}]')
        if not ref:
            continue
        cost = lambda x: lam * x[0] + (1 - lam) * x[1]      # noqa: E731
        for nm, pat in arms.items():
            ours = {}
            for (b, f) in cells:
                o = load_ours_full(f'runs/{P}fgrt_full_ord/' + pat.format(T=T, b=b, f=f))
                for i, x in (o or {}).items():
                    ours[(b, f, i)] = x
            ks = sorted(set(ref) & set(ours))
            if not ks:
                print(f'  {lam:>4.1f} {nm:<11} 缺我们的结果')
                continue
            R0 = sum(cost(ref[k]) for k in ks)
            same = [k for k in ks if frozenset(ours[k][2]) == frozenset(ref[k][2])]
            diff = [k for k in ks if k not in set(same)]
            d_same = sum(cost(ours[k]) - cost(ref[k]) for k in same)
            d_diff = sum(cost(ours[k]) - cost(ref[k]) for k in diff)
            dl = [G.length(ours[k][2]) - G.length(ref[k][2]) for k in diff]
            dturn = []
            for k in diff:
                on = ours[k][3] or G.nodes_from_edges(ours[k][2])
                dturn.append(G.turns(on) - G.turns(G.nodes_from_edges(ref[k][2])))
            dt = sum(ours[k][0] - ref[k][0] for k in diff)
            dfu = sum(ours[k][1] - ref[k][1] for k in diff)
            parts = []
            for t in ('arrival', 'departure'):
                kt = [k for k in ks if typ.get(k) == t]
                r0 = sum(cost(ref[k]) for k in kt)
                parts.append(100 * sum(cost(ours[k]) - cost(ref[k]) for k in kt) / r0 if r0 else float('nan'))
            print(f'  {lam:>4.1f} {nm:<11}{len(ks):>6}{100 * (d_same + d_diff) / R0:>+8.2f}'
                  f'{100 * len(diff) / len(ks):>8.1f}%{100 * d_same / R0:>+9.2f}{100 * d_diff / R0:>+9.2f}  '
                  f'{sum(x < -1e-6 for x in dl):>5}/{sum(x > 1e-6 for x in dl):<6}'
                  f'{(statistics.median(dl) if dl else 0.0):>12.0f}{(statistics.mean(dturn) if dturn else 0.0):>+10.2f}'
                  f'{dt:>+10.0f}{dfu:>+9.0f}{parts[0]:>+8.2f}{parts[1]:>+8.2f}')
    print('\n读法: "异路线项"占总差的大头、且越往 λ=1 越大 = 选路问题; 若同时"路长差 < 0、多转弯 > 0、时间差 > 0" '
          '= 路由器偏向短而弯的路(λ=1 时最快的往往是更长但更直的路)。')


if __name__ == '__main__':
    main()
