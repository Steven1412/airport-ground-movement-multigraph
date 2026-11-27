# -*- coding: utf-8 -*-
r"""
fast2_table.py —— (2026-11-03) run_fast2.sh 的表(只读): 主表"秒/架"第二次整列重测
    python scripts/pipeline/fast2_table.py > runs/f2_TABLE.txt

我们的方法三档: base(原版) / fast(--fast_ours) / f5(fast + 预计算静态最短路表); NAMOA* 用等价快选择; 同机同时段。
  1. 逐位比对: NAMOA* 新 vs 36 旧(exp2tm_*: 成本 + 路线); 我们 base vs 36 旧(exp2_tm, DP1 对 exp3_tm), fast / f5 vs base;
     MARL / SP-Greedy 新 vs 旧。比每架 (time, fuel)。
  2. 秒/架(按密度; 口径同 t3_table.timing): 三档并列; NAMOA* 另给只算逐架搜索(不含每批建图, Weiszer 2020 Table 5 口径)
  3. 倍数: 三档的 IL+N+O+DP10 / +DP2 对 NAMOA*-2 / NAMOA*-1(含建图 / 不含建图)
  4. 每批延迟(三个密度合计, 每 λ 60 批): NAMOA*-2 每批(含建图 / 只算搜索) vs 我们 DP10 每批 = IL+N+O 该批用时 + 该批各架 DP 用时
  5. NAMOA*-2 / -1 单架搜索用时: 中位 / 95% / 最慢 / 超过 10 s(A-SMGCS 单架上限)的比例
"""
import argparse
import json
import os
import pickle

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)
TM = 'runs/f2_tm'
VARS = ('base', 'fast', 'f5')
DENS = (('0.8', '0.8x'), ('1', '1.0x'), ('1.3', '1.3x'), ('all', '三个密度合计'))
OURS = (('IL', 'ours', 'R_{T}'), ('IL+N+O', 'ours', 'RNO_{T}'), ('IL+N+O+DP1', 'dp', 'RNO_{T}_dp1'),
        ('IL+N+O+DP2', 'dp', 'RNO_{T}_dp2'), ('IL+N+O+DP10', 'dp', 'RNO_{T}_dp10'), ('IL+N+O+DP20', 'dp', 'RNO_{T}_dp0'))
NAM = (('NAMOA*-2', 'm1', 'fm2'), ('NAMOA*-1', 'm1', 'fm1'), ('NAMOA*-STGT-2', 'm1s', 'rm2'), ('NAMOA*-STGT-1', 'm1s', 'rm1'))


def TG(v):
    return f'w{int(v):03d}'


def timing(kind, pat, cells):
    """逐字同 t3_table.timing"""
    secs, n_ac, n_cell = 0.0, 0, 0
    for (b, f) in cells:
        p = pat.format(b=b, f=f)
        if kind in ('m1', 'm1s'):
            if not os.path.exists(f'{p}/summary.json'):
                continue
            s = json.load(open(f'{p}/summary.json', encoding='utf-8'))
            secs += s['sched_s'] + ((s['pipeline_s'] - s['sched_s']) if kind == 'm1s' else 0.0)
            n_ac += int(s['n'])
        else:
            if not os.path.exists(p):
                continue
            d = json.load(open(p, encoding='utf-8'))
            secs += float(d.get('wall', 0.0))
            n_ac += len(d['aircraft'])
        n_cell += 1
    return (secs / n_ac, n_cell) if n_ac else (None, 0)


def search_per_ac(pat, cells):
    secs, n = 0.0, 0
    for (b, f) in cells:
        p = os.path.join(pat.format(b=b, f=f), 'summary.json')
        if os.path.exists(p):
            s = json.load(open(p, encoding='utf-8'))
            if 'search_s' in s:
                secs += s['search_s']
                n += int(s['n'])
    return secs / n if n else None


def diff_json(fn, fo):
    if not (os.path.exists(fn) and os.path.exists(fo)):
        return None
    A = json.load(open(fn, encoding='utf-8'))['aircraft']
    B = json.load(open(fo, encoding='utf-8'))['aircraft']
    return sum(1 for k, v in A.items() if k not in B or (v['time'], v['fuel']) != (B[k]['time'], B[k]['fuel']))


def diff_namoa(dn, do):
    fn, fo = os.path.join(dn, 'all_aircraft_costs.json'), os.path.join(do, 'all_aircraft_costs.json')
    if not (os.path.exists(fn) and os.path.exists(fo)):
        return None
    cn, co = json.load(open(fn, encoding='utf-8')), json.load(open(fo, encoding='utf-8'))
    bad = sum(1 for k, v in cn.items() if co.get(k) != v)
    pn, po = os.path.join(dn, 'all_batches_paths.pkl'), os.path.join(do, 'all_batches_paths.pkl')
    if os.path.exists(pn) and os.path.exists(po):
        a, b = pickle.load(open(pn, 'rb')), pickle.load(open(po, 'rb'))
        if isinstance(a, dict) and isinstance(b, dict):
            bad += sum(1 for k, v in a.items() if repr(b.get(k)) != repr(v))
    return bad


def fmt(x, w=8, d=2):
    return f'{x:>{w}.{d}f}' if isinstance(x, (int, float)) else f'{"—":>{w}}'


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def ours_batch_lat(var, T, cells, dp='dp10'):
    """我们 IL+N+O+DP 每批延迟 = IL+N+O 该批 sec + 该批各架 DP 用时(dp_per_aircraft)。"""
    out = []
    for (b, f) in cells:
        pr = f'{TM}/{var}/RNO_{T}_{b}_{f}.json'
        pd = f'{TM}/{var}/RNO_{T}_{dp}_{b}_{f}.json'
        if not (os.path.exists(pr) and os.path.exists(pd)):
            continue
        R, D = json.load(open(pr, encoding='utf-8')), json.load(open(pd, encoding='utf-8'))
        dpa = D.get('dp_per_aircraft', {})
        bo = R.get('best_orders', {})
        for row in R.get('batches', []):
            if not isinstance(row, dict) or 'sec' not in row:
                continue
            ids = [str(x) for x in bo.get(str(row['batch']), [])]
            out.append(float(row['sec']) + sum(float(dpa.get(i, 0.0)) for i in ids))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', default=','.join(f'{b}_{f}' for b in (2884, 3000, 3200, 3400) for f in ('0.8', '1', '1.3')))
    ap.add_argument('--weights', default='0,500,1000')
    a = ap.parse_args()
    cells = [tuple(c.split('_')) for c in a.cells.split(',') if c]
    ws = [int(x) for x in a.weights.split(',')]
    print('################ 主表"秒/架"第二次整列重测(同机同时段; 我们三档 base / fast / f5) ################')
    print('base = 原版; fast = --fast_ours; f5 = fast + 预计算静态最短路表(开头加载不计时); NAMOA* 用等价快选择')
    print('只算搜索 = NAMOA* 参考实现 逐架 runTimes 之和(不含每批建图, Weiszer 2020 Table 5 口径)\n')

    print('======== 1. 逐位比对(每格不同的架数; 合计 same = 0) ========')
    tot = {'same': 0, 'diff': 0, 'miss': 0}

    def tally(r):
        tot['miss' if r is None else ('same' if r == 0 else 'diff')] += 1
        return '—' if r is None else ('same' if r == 0 else f'D{r}')
    for v in ws:
        T = TG(v)
        for name, _k, kind in NAM:
            row = [tally(diff_namoa(f'runs/f2_{kind}_{T}_{b}_{f}', f'runs/exp2tm_{kind}_{T}_{b}_{f}')) for (b, f) in cells]
            print(f'  λ={v / 1000:<4} {name:<14} 新 vs 旧  ' + ' '.join(f'{x:>5}' for x in row))
        for nm, fn in (('MARL', 'marl'), ('SP-Greedy', 'greedy')):
            row = [tally(diff_json(f'{TM}/{fn}_{T}_{b}_{f}.json', f'runs/exp2_tm/{fn}_{T}_{b}_{f}.json')) for (b, f) in cells]
            print(f'  λ={v / 1000:<4} {nm:<14} 新 vs 旧  ' + ' '.join(f'{x:>5}' for x in row))
        for name, _k, pat in OURS:
            p = pat.format(T=T)
            old = ('runs/exp3_tm/' if p.endswith('_dp1') else 'runs/exp2_tm/') + p
            row = [tally(diff_json(f'{TM}/base/{p}_{b}_{f}.json', f'{old}_{b}_{f}.json')) for (b, f) in cells]
            print(f'  λ={v / 1000:<4} {name:<14} base vs 旧 ' + ' '.join(f'{x:>5}' for x in row))
            for var in ('fast', 'f5'):
                row = [tally(diff_json(f'{TM}/{var}/{p}_{b}_{f}.json', f'{TM}/base/{p}_{b}_{f}.json')) for (b, f) in cells]
                print(f'  λ={v / 1000:<4} {name:<14} {var:<4} vs base ' + ' '.join(f'{x:>5}' for x in row))
    print(f'  合计: same {tot["same"]}, 不同 {tot["diff"]}, 缺 {tot["miss"]}\n')

    print('======== 2. 秒/架(按密度) ========')
    for dk, dn in DENS:
        cs = cells if dk == 'all' else [c for c in cells if c[1] == dk]
        if not cs:
            continue
        print(f'---- 密度 {dn}({len(cs)} 格) ----')
        print(f'    {"方法":<26}' + ''.join(f'{"λ=" + str(v / 1000):>10}' for v in ws))
        for name, kind, k2 in NAM:
            print(f'    {name:<26}' + ''.join(fmt(timing(kind, f'runs/f2_{k2}_{TG(v)}_{{b}}_{{f}}', cs)[0], 10, 3) for v in ws))
            if k2 in ('fm2', 'fm1'):
                print(f'    {name + " 只算搜索":<26}' + ''.join(fmt(search_per_ac(f'runs/f2_{k2}_{TG(v)}_{{b}}_{{f}}', cs), 10, 3) for v in ws))
        for nm, fn in (('MARL', 'marl'), ('SP-Greedy', 'greedy')):
            print(f'    {nm:<26}' + ''.join(fmt(timing('marl', f'{TM}/{fn}_{TG(v)}_{{b}}_{{f}}.json', cs)[0], 10, 3) for v in ws))
        for name, kind, pat in OURS:
            for var in VARS:
                print(f'    {name + " [" + var + "]":<26}' + ''.join(
                    fmt(timing(kind, f'{TM}/{var}/{pat.format(T=TG(v))}_{{b}}_{{f}}.json', cs)[0], 10, 3) for v in ws))
        print()

    print('======== 3. 倍数: NAMOA* ÷ 我们(括号 = NAMOA* 只算搜索) ========')
    for dk, dn in DENS:
        cs = cells if dk == 'all' else [c for c in cells if c[1] == dk]
        if not cs:
            continue
        print(f'---- 密度 {dn} ----')
        for v in ws:
            T = TG(v)
            n2, n1 = timing('m1', f'runs/f2_fm2_{T}_{{b}}_{{f}}', cs)[0], timing('m1', f'runs/f2_fm1_{T}_{{b}}_{{f}}', cs)[0]
            s2, s1 = search_per_ac(f'runs/f2_fm2_{T}_{{b}}_{{f}}', cs), search_per_ac(f'runs/f2_fm1_{T}_{{b}}_{{f}}', cs)
            for nm, pat in (('DP10', 'RNO_{T}_dp10'), ('DP2', 'RNO_{T}_dp2')):
                cols = []
                for var in VARS:
                    o = timing('dp', f'{TM}/{var}/{pat.format(T=T)}_{{b}}_{{f}}.json', cs)[0]
                    r = [x / o if (x and o) else None for x in (n2, s2, n1, s1)]
                    cols.append(f'{var} {fmt(o, 5, 3)}s: -2 x{fmt(r[0], 5, 1)}(x{fmt(r[1], 5, 1)}) -1 x{fmt(r[2], 4, 1)}(x{fmt(r[3], 4, 1)})')
                print(f'    λ={v / 1000:<4} +{nm:<5} ' + ' | '.join(cols))
        print()

    print('======== 4. 每批延迟(秒; 三个密度合计, 每 λ 60 批): 中位 / 95% / 最慢 ========')
    for v in ws:
        T = TG(v)
        incl, srch = [], []
        for (b, f) in cells:
            p = f'runs/f2_fm2_{T}_{b}_{f}/summary.json'
            if os.path.exists(p):
                s = json.load(open(p, encoding='utf-8'))
                incl += [float(x) for x in s.get('sched_per_batch', [])]
                srch += [float(x) for x in s.get('search_per_batch', [])]
        line = f'    λ={v / 1000:<4} NAMOA*-2 含建图 {fmt(pct(incl, .5), 6, 1)} {fmt(pct(incl, .95), 6, 1)} {fmt(max(incl) if incl else None, 6, 1)}'
        line += f' | 只算搜索 {fmt(pct(srch, .5), 6, 1)} {fmt(pct(srch, .95), 6, 1)} {fmt(max(srch) if srch else None, 6, 1)}'
        print(line)
        for var in VARS:
            lat = ours_batch_lat(var, T, cells)
            print(f'    {"":<10} 我们 DP10 [{var:<4}] {fmt(pct(lat, .5), 6, 2)} {fmt(pct(lat, .95), 6, 2)} '
                  f'{fmt(max(lat) if lat else None, 6, 2)}  ({len(lat)} 批)')
    print()

    print('======== 5. NAMOA* 单架搜索用时(秒; 三个密度合计): 中位 / 95% / 最慢 / 超过 10 s 的比例 ========')
    for kind, nm in (('fm2', 'NAMOA*-2'), ('fm1', 'NAMOA*-1')):
        for v in ws:
            xs = []
            for (b, f) in cells:
                p = f'runs/f2_{kind}_{TG(v)}_{b}_{f}/summary.json'
                if os.path.exists(p):
                    xs += [float(x) for x in json.load(open(p, encoding='utf-8')).get('search_per_aircraft', [])]
            over = sum(1 for x in xs if x > 10.0)
            print(f'    {nm:<9} λ={v / 1000:<4} {len(xs):>4} 架  {fmt(pct(xs, .5), 6, 2)} {fmt(pct(xs, .95), 6, 2)} '
                  f'{fmt(max(xs) if xs else None, 7, 2)}  超过 10 s: {over} 架 ({100 * over / max(len(xs), 1):.1f}%)')


if __name__ == '__main__':
    main()
