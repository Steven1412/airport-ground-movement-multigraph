# -*- coding: utf-8 -*-
r"""Compare reproduced outputs with the original run directories, aircraft by aircraft (exact equality of time and fuel).
    python tools/compare_runs.py --orig /path/to/original/repo [--prefix smoke_] [--cells 3000_1] [--ws3 500] [--subset]
Run from the release root after reproduce/run_main.sh. --prefix is the output prefix of the reproduction (smoke runs use
smoke_); --subset compares only the aircraft present in the new outputs (smoke runs plan only the first batch)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'pipeline'))
import t3_table as T3                                  # noqa: E402  (chdir to the repository root on import)

E2, W5 = T3.E2, T3.W5


def exists_run(d):
    return os.path.exists(d.format(b='3000', f='1') + '/summary.json')


def rows_for(root, P, v, cells, orig):
    """(name, kind, pattern) of every method of the main table, as absolute patterns under root."""
    T = W5.tg(v)
    ref = os.path.join(root, 'runs', f'{P}tlfg_{T}_{{b}}_{{f}}')
    st2 = os.path.join(root, 'runs', f'{P}tlm1_{T}_{{b}}_{{f}}')
    if orig and int(v) == 500:                         # the original lambda = 0.5 runs used other names (same commands)
        alt = os.path.join(root, 'runs', 't8fg_{b}_{f}')
        ref = alt if exists_run(alt) else ref
        alt = os.path.join(root, 'runs', 't8m1_w500_{b}_{f}')
        st2 = st2 if exists_run(st2) else alt
    out = [('NAMOA*-2', 'm1', ref), ('NAMOA*-STGT-2', 'm1', st2)]
    ex = 'exp2' if int(v) in (0, 1000) else 'exp3'     # as in reproduce/run_main.sh and the published tables
    out.append(('MARL', 'marl', os.path.join(root, 'runs', f'{P}{ex}_marl_{T}', '{b}_{f}.json')))
    out.append(('SP-Greedy', 'marl', os.path.join(root, 'runs', f'{P}{ex}_greedy_{T}', '{b}_{f}.json')))
    for nm, kind, pat, _tk, _tp in T3.arms(P, v, cells):
        if not nm.startswith(('NAMOA*-2', 'NAMOA*-STGT-2', 'MARL', 'SP-Greedy')):
            out.append((nm, kind, os.path.join(root, pat)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig', required=True)
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', default=','.join(f'{b}_{f}' for b in ('2884', '3000', '3200', '3400') for f in ('0.8', '1', '1.3')))
    ap.add_argument('--ws3', default='0,500,1000')
    ap.add_argument('--subset', action='store_true', help='compare only the aircraft present in the new outputs (smoke runs)')
    a = ap.parse_args()
    cells = [tuple(c.split('_')) for c in a.cells.split(',')]
    ws = [int(x) for x in a.ws3.split(',')]
    tot = {'same': 0, 'diff': 0, 'miss': 0}
    for v in ws:
        new = rows_for(ROOT, a.prefix, v, cells, False)
        old = {nm: (kind, pat) for nm, kind, pat in rows_for(os.path.abspath(a.orig), '', v, cells, True)}
        for nm, kind, pn in new:
            po = old[nm][1]
            for (b, f) in cells:
                n = E2.gather(pn, [(b, f)], kind)[0]
                o = E2.gather(po, [(b, f)], kind)[0]
                if not n or not o:
                    tot['miss'] += 1
                    print(f'  MISSING  {nm:16} w{v:04d} {b}_{f}  new={len(n)} orig={len(o)}')
                    continue
                if a.subset:
                    o = {k: x for k, x in o.items() if k in n}
                same = set(n) == set(o) and all(n[k] == o[k] for k in n)
                tot['same' if same else 'diff'] += 1
                if not same:
                    nd = sum(1 for k in set(n) & set(o) if n[k] != o[k])
                    print(f'  DIFF     {nm:16} w{v:04d} {b}_{f}  aircraft differing {nd}/{len(o)}; '
                          f'only-new {len(set(n) - set(o))}, only-orig {len(set(o) - set(n))}')
                else:
                    print(f'  same     {nm:16} w{v:04d} {b}_{f}  {len(n)} aircraft')
    print(f"\n{tot['same']} identical, {tot['diff']} different, {tot['miss']} missing  (method x weight x test case)")
    print('VERDICT:', 'REPRODUCED (bit-identical)' if tot['diff'] == 0 and tot['miss'] == 0 else 'NOT fully reproduced')


if __name__ == '__main__':
    main()
