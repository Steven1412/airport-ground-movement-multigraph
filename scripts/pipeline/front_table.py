# -*- coding: utf-8 -*-
r"""
front_table.py —— (2026-10-21 组会后) 主表所有方法在 11 个权重上的时间–油耗前沿: HV + C-metric, 按密度(只读)
    python scripts/pipeline/front_table.py --cells 2884_0.8,...,3400_1.3 [--prefix smoke_] [--ws 0,100,...,1000]

每个方法、每个权重 = 一个点(该密度全部飞机的总滑行时间, 总油耗; 只算和 NAMOA*-2 共同排进的飞机)。
HV: 同一密度里所有方法的所有点一起做 min–max 归一化到 [0,1], 参考点 (1.1, 1.1), 越大越好。
C(A,B): B 的点里被 A 的某个点支配(两项都不差、至少一项更好)的比例。表里给每个方法对 NAMOA*-2 和对 IL+N+O+DP10 的双向 C。
另把所有点写到 runs/{prefix}fronts_points.csv(画前沿图用)。迁移四种方式的前沿在 meet_table ① 里, 这里不重复。
MARL / SP-Greedy 的计划里有冲突, 它们的点只作参考。
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp2_table as E2                                # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)

TG = E2.TG
DENS = (('0.8', '0.8x'), ('1', '1.0x'), ('1.3', '1.3x'), ('all', 'all'))
OURS = 'IL+N+O+DP10'


def pick(new, old):
    return new if glob.glob(new.replace('{b}_{f}', '*')) else old


def arms(P, v, cells):
    T = TG(v)
    OF = f'runs/{P}fgrt_full_ord'
    marl = pick(f'runs/{P}exp3_marl_{T}/{{b}}_{{f}}.json',
                f'runs/{P}t8marl/{{b}}_{{f}}.json' if v == 500 else f'runs/{P}exp2_marl_{T}/{{b}}_{{f}}.json')
    gr = pick(f'runs/{P}exp3_greedy_{T}/{{b}}_{{f}}.json',
              f'runs/{P}t8marl_greedy/{{b}}_{{f}}.json' if v == 500 else f'runs/{P}exp2_greedy_{T}/{{b}}_{{f}}.json')
    return [
        ('NAMOA*-1', 'm1', f'runs/{P}fgm1_{T}_{{b}}_{{f}}'),
        ('NAMOA*-STGT-2', 'm1', E2.stgt2_pat(P, v, cells)),
        ('NAMOA*-STGT-1', 'm1', f'runs/{P}rdm1_{T}_{{b}}_{{f}}'),
        ('MARL', 'marl', marl),
        ('SP-Greedy', 'marl', gr),
        ('IL', 'ours', f'{OF}/R3_{T}_{{b}}_{{f}}.json'),
        ('IL+N+O', 'ours', f'{OF}/R3cNS_{T}_{{b}}_{{f}}.json'),
        ('IL+N+O+DP1', 'ours', f'{OF}/R3cNS_{T}_dp1_{{b}}_{{f}}.json'),
        ('IL+N+O+DP2', 'ours', f'{OF}/R3cNS_{T}_dp2_{{b}}_{{f}}.json'),
        ('IL+N+O+DP10', 'ours', f'{OF}/R3cNS_{T}_dp10_{{b}}_{{f}}.json'),
        ('IL+N+O+DP20', 'ours', f'runs/{P}wang5_ndp/O_{T}_dp0_{{b}}_{{f}}.json'),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--ws', default=','.join(str(v) for v in range(0, 1001, 100)))
    a = ap.parse_args()
    P = a.prefix
    cells_all = [tuple(c.split('_')) for c in a.cells.split(',')]
    ws = [int(x) for x in a.ws.split(',')]
    csv = [('density', 'method', 'lambda', 'total_time_s', 'total_fuel_kg', 'n_aircraft')]
    print(f'=== 11 点前沿(各权重 = 该密度全部飞机的总时间 / 总油), {len(ws)} 个权重; HV 归一化在同一密度的所有方法上做, 参考点 (1.1, 1.1) ===')
    for fac, lab in DENS:
        cells = [(b, f) for (b, f) in cells_all if fac == 'all' or f == fac]
        if not cells:
            continue
        pts, miss = {}, {}
        for v in ws:
            ref = E2.ref_of(P, v, cells)
            if not ref:
                miss.setdefault('NAMOA*-2', []).append(v)
                continue
            pts.setdefault('NAMOA*-2', []).append((sum(x[0] for x in ref.values()), sum(x[1] for x in ref.values()), v, len(ref)))
            for nm, kind, pat in arms(P, v, cells):
                d, _c, _ok, _w, n = E2.gather(pat, cells, kind)
                ks = set(ref) & set(d)
                if n < len(cells) or not ks:
                    miss.setdefault(nm, []).append(v)
                    continue
                pts.setdefault(nm, []).append((sum(d[k][0] for k in ks), sum(d[k][1] for k in ks), v, len(ks)))
        for nm, pp in pts.items():
            for (t, fu, v, n) in pp:
                csv.append((lab, nm, f'{v / 1000:.1f}', f'{t:.1f}', f'{fu:.1f}', str(n)))
        allp = [(p[0], p[1]) for pp in pts.values() for p in pp]
        if not allp:
            print(f'\n--- 密度 {lab}: 缺数据 ---')
            continue
        mx = (max(p[0] for p in allp), max(p[1] for p in allp))
        mn = (min(p[0] for p in allp), min(p[1] for p in allp))
        nz = lambda p: ((p[0] - mn[0]) / max(mx[0] - mn[0], 1e-9), (p[1] - mn[1]) / max(mx[1] - mn[1], 1e-9))   # noqa: E731
        F = {k: [nz(p) for p in v] for k, v in pts.items()}
        print(f'\n--- 密度 {lab}({len(cells)} 格); 归一化区间: 时间 {mn[0]:.0f}–{mx[0]:.0f} s, 油 {mn[1]:.0f}–{mx[1]:.0f} kg ---')
        print(f'    {"方法":16}{"点数":>5}{"HV":>8}{"C(它,NAMOA*-2)":>16}{"C(NAMOA*-2,它)":>16}{"C(它,ours)":>12}{"C(ours,它)":>12}')
        for nm in ['NAMOA*-2'] + [x[0] for x in arms(P, ws[0], cells)]:
            if nm not in F:
                print(f'    {nm:16}  缺(权重 {",".join(str(v / 1000) for v in miss.get(nm, []))})')
                continue
            full = len(F[nm]) == len(ws)
            c = lambda A, B: (f'{E2.cmetric(F[A], F[B]):.2f}' if (A in F and B in F) else '—')   # noqa: E731
            note = '' if full else f'  [只有 {len(F[nm])}/{len(ws)} 个权重, HV 不可比]'
            print(f'    {nm:16}{len(F[nm]):>5}{E2.hv2(F[nm], (1.1, 1.1)):>8.3f}{c(nm, "NAMOA*-2"):>16}{c("NAMOA*-2", nm):>16}'
                  f'{c(nm, OURS):>12}{c(OURS, nm):>12}{note}')
    out = f'runs/{P}fronts_points.csv'
    with open(out, 'w', encoding='utf-8', newline='\n') as fh:
        for r in csv:
            fh.write(','.join(r) + '\n')
    print(f'\n所有点 -> {out}({len(csv) - 1} 行)')


if __name__ == '__main__':
    main()
