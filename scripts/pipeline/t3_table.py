# -*- coding: utf-8 -*-
r"""
t3_table.py —— (2026-10-21 组会后) 主表按密度拆开 + 新列序(同一 λ 的成本和时间挨着)+ 新方法名(只读)
    python scripts/pipeline/t3_table.py --cells 2884_0.8,...,3400_1.3 [--prefix smoke_]

每个密度(0.8x / 1.0x / 1.3x)一张表, 最后再给三个密度合起来的一张:
  行: NAMOA*-2(参照) / NAMOA*-1 / NAMOA*-STGT-2 / NAMOA*-STGT-1 / MARL / SP-Greedy /
      IL(只用路由器) / IL+N+O / IL+N+O+DP1 / +DP2 / +DP10 / +DP20(全部剖面: 中型机 10、重型机 20)
  列: λ=0 成本差% / λ=0 秒每架 | λ=0.5 ... | λ=1 ... | 冲突(同边区间重叠对, λ=0/0.5/1)
成本差 = 该密度全部飞机总成本对 NAMOA*-2 同一批飞机总成本的差; * = 配对置换检验(该密度的批), 同一方法 3 个权重 Holm 校正。
计时 = exp2 第 E 段(同一台机器, 每个时段 × 密度前 5 批, 最多 8 个任务同时跑), 按密度分组; DP1 的计时来自 exp3。
MARL / SP-Greedy: λ=0.5 若有 exp3 重训/重跑的结果(与 λ=0、1 同设置)就用它, 否则用旧的 t8marl。
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp2_table as E2                                # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)

W5 = E2.W5
TG = E2.TG
DENS = (('0.8', '0.8x'), ('1', '1.0x'), ('1.3', '1.3x'), ('all', '三个密度合计'))


def pick(new, old):
    return new if glob.glob(new.replace('{b}_{f}', '*')) else old


def arms(P, v, cells):
    T = TG(v)
    OF, TM = f'runs/{P}fgrt_full_ord', f'runs/{P}exp2_tm'
    marl = pick(f'runs/{P}exp3_marl_{T}/{{b}}_{{f}}.json',
                f'runs/{P}t8marl/{{b}}_{{f}}.json' if v == 500 else f'runs/{P}exp2_marl_{T}/{{b}}_{{f}}.json')
    gr = pick(f'runs/{P}exp3_greedy_{T}/{{b}}_{{f}}.json',
              f'runs/{P}t8marl_greedy/{{b}}_{{f}}.json' if v == 500 else f'runs/{P}exp2_greedy_{T}/{{b}}_{{f}}.json')
    return [  # (名字, 成本数据 kind, 成本 pattern, 计时 kind, 计时 pattern)
        ('NAMOA*-2 (ref)', 'ref', None, 'm1', f'runs/{P}exp2tm_fm2_{T}_{{b}}_{{f}}'),
        ('NAMOA*-1', 'm1', f'runs/{P}fgm1_{T}_{{b}}_{{f}}', 'm1', f'runs/{P}exp2tm_fm1_{T}_{{b}}_{{f}}'),
        ('NAMOA*-STGT-2', 'm1', E2.stgt2_pat(P, v, cells), 'm1s', f'runs/{P}exp2tm_rm2_{T}_{{b}}_{{f}}'),
        ('NAMOA*-STGT-1', 'm1', f'runs/{P}rdm1_{T}_{{b}}_{{f}}', 'm1s', f'runs/{P}exp2tm_rm1_{T}_{{b}}_{{f}}'),
        ('MARL', 'marl', marl, 'marl', f'{TM}/marl_{T}_{{b}}_{{f}}.json'),
        ('SP-Greedy', 'marl', gr, 'marl', f'{TM}/greedy_{T}_{{b}}_{{f}}.json'),
        ('IL', 'ours', f'{OF}/R3_{T}_{{b}}_{{f}}.json', 'ours', f'{TM}/R_{T}_{{b}}_{{f}}.json'),
        ('IL+N+O', 'ours', f'{OF}/R3cNS_{T}_{{b}}_{{f}}.json', 'ours', f'{TM}/RNO_{T}_{{b}}_{{f}}.json'),
        ('IL+N+O+DP1', 'ours', f'{OF}/R3cNS_{T}_dp1_{{b}}_{{f}}.json', 'dp', f'runs/{P}exp3_tm/RNO_{T}_dp1_{{b}}_{{f}}.json'),
        ('IL+N+O+DP2', 'ours', f'{OF}/R3cNS_{T}_dp2_{{b}}_{{f}}.json', 'dp', f'{TM}/RNO_{T}_dp2_{{b}}_{{f}}.json'),
        ('IL+N+O+DP10', 'ours', f'{OF}/R3cNS_{T}_dp10_{{b}}_{{f}}.json', 'dp', f'{TM}/RNO_{T}_dp10_{{b}}_{{f}}.json'),
        ('IL+N+O+DP20', 'ours', f'runs/{P}wang5_ndp/O_{T}_dp0_{{b}}_{{f}}.json', 'dp', f'{TM}/RNO_{T}_dp0_{{b}}_{{f}}.json'),
    ]


def timing(kind, pat, cells):
    """同 exp2_table.part_E 的算法, 只在给定格子上合计 -> 秒/架(或 None)"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--ws3', default='0,500,1000')
    a = ap.parse_args()
    P = a.prefix
    cells_all = [tuple(c.split('_')) for c in a.cells.split(',')]
    ws = [int(x) for x in a.ws3.split(',')]
    print('=== 主表(按密度): 成本差 % 对 NAMOA*-2(负 = 更便宜, * = 置换检验 p<0.05, 同一方法 3 个权重 Holm) | 秒/架 ===')
    print('    冲突 = 不同飞机在同一条边上占用时段重叠的区间对数(同一对飞机在几条边上重叠就算几次); 排序/预留类方法按构造为 0')
    for fac, lab in DENS:
        cells = [(b, f) for (b, f) in cells_all if fac == 'all' or f == fac]
        if not cells:
            continue
        bms = E2.bms_of(cells)
        print(f'\n######## 密度 {lab}({len(cells)} 格) ########')
        hdr = ''.join(f'{"λ=" + str(v / 1000):>14}{"秒/架":>9}' for v in ws)
        print(f'    {"方法":16}{hdr}   冲突(各 λ)   排进')
        rows, adj = {}, {}
        refs = {v: E2.ref_of(P, v, cells) for v in ws}
        for v in ws:
            for nm, kind, pat, tk, tp in arms(P, v, cells):
                if kind == 'ref':
                    res, conf, ok, tot = None, None, len(refs[v]), len(refs[v])
                else:
                    d, conf, (ok, tot), _w, n = E2.gather(pat, cells, kind)
                    res = W5.compare(refs[v], d, v / 1000.0, bms) if (refs[v] and d) else None
                    if kind == 'm1':
                        conf = None
                t, nt = timing(tk, tp, cells)
                rows.setdefault(nm, {})[v] = (res, conf, ok, tot, t)
        for nm, r in rows.items():
            adj[nm] = W5.holm({v: r[v][0]['p_perm'] for v in ws if r[v][0]})
        for nm, r in rows.items():
            line = f'    {nm:16}'
            confs, oks = [], []
            for v in ws:
                res, conf, ok, tot, t = r[v]
                if nm.startswith('NAMOA*-2'):
                    c = '0 (ref)'
                elif res:
                    c = f'{res["tot"]:+.2f}{"*" if adj[nm].get(v, 1.0) < 0.05 else " "}'
                else:
                    c = '缺'
                line += f'{c:>14}{(f"{t:.2f}" if t is not None else "—"):>9}'
                confs.append('—' if conf is None else str(conf))
                oks.append(f'{ok}/{tot}')
            print(line + f'   {"/".join(confs):>12}   {" ".join(oks)}')
        # 置信区间单独一张小表(主表太宽)
        print(f'    95% CI(对 NAMOA*-2, 批 bootstrap):')
        for nm, r in rows.items():
            if nm.startswith('NAMOA*-2'):
                continue
            cis = '  '.join((f'[{r[v][0]["ci"][0]:+.2f},{r[v][0]["ci"][1]:+.2f}]' if r[v][0] else '缺') for v in ws)
            print(f'      {nm:16}{cis}')


if __name__ == '__main__':
    main()
