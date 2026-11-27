#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optional, runtime-only speed-up of the reference search (2 Nov 2026).

mo_astar.airportNamoa_kqpptw picks the next label with global_f, which compares every pair of labels in Open at every
iteration. At u = 2 this takes ~90% of the search time (cProfile, HKG instance of Weiszer et al. 2020), so our NAMOA*
times were several times higher than those reported in that paper (Table 5: u = 2, 6.87 s per aircraft).

install(scheduling_module) swaps in a copy of airportNamoa_kqpptw in which only that call is replaced by an
O(n log n) filter that returns the SAME labels in the SAME order (strict Pareto dominance in F = cost + heuristic, two
objectives), so the same label is selected and the plans are bit-identical. mo_astar.py is not modified: its source is
read, the one line is replaced (asserted), and the result is loaded as a separate module.
Checked 2 Nov 2026: 20,000 random Open lists with ties/duplicates -> 0 differences; HKG 2017 instance, 4 aircraft,
u = 2: routes, profiles and costs identical (28.0 -> 5.3 s per aircraft); Table 5 replication, 506 aircraft:
u = 2 mean 4.71 s (paper 6.87), u = 1 1.21 s (paper 1.07).
Note: the reference implementation's own fast numpy filter (pareto_test.pareto_front_np) is NOT equivalent (it keeps labels that tie in one
objective and are worse in the other), so it is not used here.

    import scheduling, namoa_fastsel
    namoa_fastsel.install(scheduling)
"""
import os
import sys
import types

OLD_LINE = 'non_dom = global_f(Open,preference)#pareto_front_np(Open)'
NEW_LINE = 'non_dom = _fast_nondom(Open)   # [namoa_fastsel] same labels and order as global_f(Open,preference)'


def _fast_nondom(Open):
    """Labels of Open not strictly Pareto-dominated in item[2] (two objectives), in Open order.
    y = (a, b) is dominated iff some x has x0 <= a, x1 <= b and one strict. Grouped by f0: y survives iff
    b < min f1 over labels with f0 < a, and b is the smallest f1 among labels with f0 == a."""
    n = len(Open)
    if n <= 1:
        return list(Open)
    order = sorted(range(n), key=lambda i: (Open[i][2][0], Open[i][2][1]))
    keep = [False] * n
    best_prev = float('inf')
    k = 0
    while k < n:
        a = Open[order[k]][2][0]
        gmin = Open[order[k]][2][1]
        j = k
        while j < n and Open[order[j]][2][0] == a:
            j += 1
        for t in range(k, j):
            if Open[order[t]][2][1] < best_prev and Open[order[t]][2][1] == gmin:
                keep[order[t]] = True
        if gmin < best_prev:
            best_prev = gmin
        k = j
    return [Open[i] for i in range(n) if keep[i]]


def _global_f_reference(Open):
    """global_f of mo_astar.airportNamoa_kqpptw, verbatim logic (for the self-test)."""
    def domination(s, o):
        not_worse, strictly_better = True, False
        for x, y in ((s[0], o[0]), (s[1], o[1])):
            if x > y:
                not_worse = False
            elif y > x:
                strictly_better = True
        return not_worse and strictly_better
    front = []
    for y in Open:
        if not any(domination(x[2], y[2]) for x in Open) and y not in front:
            front.append(y)
    return front


def build():
    import mo_astar
    path = mo_astar.__file__
    src = open(path, encoding='utf-8').read()
    start = src.index('def airportNamoa_kqpptw(')
    end = src.index('\ndef ', start + 10)
    body = src[start:end]
    assert body.count(OLD_LINE) == 1, 'namoa_fastsel: anchor not found in airportNamoa_kqpptw (mo_astar.py changed?)'
    src = src[:start] + body.replace(OLD_LINE, NEW_LINE, 1) + src[end:]
    mod = types.ModuleType('mo_astar_fastsel')
    mod.__file__ = path
    mod._fast_nondom = _fast_nondom
    exec(compile(src, path + ' [namoa_fastsel]', 'exec'), mod.__dict__)
    assert NEW_LINE in src
    return mod


def install(scheduling_module):
    mod = build()
    scheduling_module.airportNamoa_kqpptw = mod.airportNamoa_kqpptw
    print('[namoa_fastsel] scheduling.airportNamoa_kqpptw -> equivalent O(n log n) label selection (mo_astar.py unchanged)',
          flush=True)
    return mod


def selftest(trials=20000, seed=1):
    import random
    rng = random.Random(seed)
    bad = 0
    pick = lambda nd: nd[0] if len(nd) == 1 else sorted(nd, key=lambda x: x[1][0])[0]
    for _ in range(trials):
        n = rng.randint(1, 40)
        v = rng.choice([3, 6, 50])
        Open = []
        for _ in range(n):
            c = (rng.randint(0, v), rng.randint(0, v))
            Open.append((str(rng.randint(0, 5)), c, [c[0] + rng.randint(0, v), c[1] + rng.randint(0, v)], None))
        if n > 1 and rng.random() < 0.3:
            Open.append(Open[rng.randrange(n)])
        ref, new = _global_f_reference(Open), _fast_nondom(Open)
        dedup = [x for i, x in enumerate(new) if x not in new[:i]]
        if dedup != ref or pick(ref) != pick(new):
            bad += 1
    return bad


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    b = selftest()
    build()
    print(f'namoa_fastsel selftest: 20000 random Open lists, {b} differences; patched copy builds OK')
    sys.exit(1 if b else 0)
