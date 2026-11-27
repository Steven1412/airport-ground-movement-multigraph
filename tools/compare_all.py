# -*- coding: utf-8 -*-
r"""Compare every per-aircraft output of the original runs with the reproduction, aircraft by aircraft (exact time and fuel).
    python tools/compare_all.py --orig /path/to/original/repo [--prefix smoke_] [--subset]
Original outputs are found under <orig>/runs: directories with all_aircraft_costs.json (NAMOA* runs) and JSON files with an
"aircraft" table (our pipeline, MARL, SP-Greedy, learning-curve evaluations). Each is compared with the file of the same relative
path in this repository (with the output prefix); the original lambda = 0.5 runs t8fg_* / t8m1_w500_* correspond to
tlfg_w500_* / tlm1_w500_* (same commands). Results are grouped by output directory."""
import argparse
import collections
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    """-> {aircraft id: (time, fuel)} or None."""
    if os.path.isdir(path):
        p = os.path.join(path, 'all_aircraft_costs.json')
        if not os.path.exists(p):
            return None
        return {str(k): (float(v['time']), float(v['fuel'])) for k, v in json.load(open(p, encoding='utf-8')).items()}
    if not os.path.exists(path):
        return None
    try:
        d = json.load(open(path, encoding='utf-8'))
    except (ValueError, UnicodeDecodeError):
        return None
    A = d.get('aircraft') if isinstance(d, dict) else None
    if not isinstance(A, dict):
        return None
    return {str(k): (float(v['time']), float(v['fuel'])) for k, v in A.items() if isinstance(v, dict) and 'time' in v}


def targets(orig_runs):
    for dp, dns, fns in os.walk(orig_runs):
        rel = os.path.relpath(dp, orig_runs).replace(os.sep, '/')
        if 'all_aircraft_costs.json' in fns:
            yield rel, True
            dns[:] = []
            continue
        for fn in fns:
            if fn.endswith('.json'):
                yield (fn if rel == '.' else f'{rel}/{fn}'), False


def new_name(rel, P):
    m = re.match(r't8fg_(.+)$', rel)
    if m:
        rel = f'tlfg_w500_{m.group(1)}'
    m = re.match(r't8m1_w500_(.+)$', rel)
    if m:
        rel = f'tlm1_w500_{m.group(1)}'
    head, _, tail = rel.partition('/')
    return P + head + ('/' + tail if tail else '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig', required=True)
    ap.add_argument('--prefix', default='')
    ap.add_argument('--subset', action='store_true', help='compare only aircraft present in the new outputs (smoke runs)')
    a = ap.parse_args()
    orig_runs = os.path.join(os.path.abspath(a.orig), 'runs')
    stat = collections.defaultdict(lambda: collections.Counter())
    bad = []
    for rel, is_dir in targets(orig_runs):
        o = load(os.path.join(orig_runs, rel))
        if o is None:
            continue
        grp = re.sub(r'_(w\d+|\d{4}_[\d.]+).*$', '', rel.split('/')[0])
        n = load(os.path.join(ROOT, 'runs', new_name(rel, a.prefix)))
        if n is None:
            stat[grp]['missing'] += 1
            continue
        if a.subset:
            o = {k: x for k, x in o.items() if k in n}
            if not o:
                stat[grp]['missing'] += 1
                continue
        if set(n) == set(o) and all(n[k] == o[k] for k in n):
            stat[grp]['same'] += 1
        else:
            stat[grp]['diff'] += 1
            nd = sum(1 for k in set(n) & set(o) if n[k] != o[k])
            bad.append(f'  DIFF {rel}: {nd}/{len(o)} aircraft differ, only-new {len(set(n) - set(o))}, only-orig {len(set(o) - set(n))}')
    tot = collections.Counter()
    print(f'{"group":28}{"same":>8}{"diff":>8}{"missing":>9}')
    for g in sorted(stat):
        s = stat[g]
        tot.update(s)
        print(f'{g:28}{s["same"]:8}{s["diff"]:8}{s["missing"]:9}')
    print(f'{"TOTAL":28}{tot["same"]:8}{tot["diff"]:8}{tot["missing"]:9}')
    print('\n'.join(bad[:60]))
    print('VERDICT:', 'all compared outputs bit-identical' if tot['diff'] == 0 else f'{tot["diff"]} outputs differ',
          f'({tot["missing"]} original outputs not reproduced)')


if __name__ == '__main__':
    main()
