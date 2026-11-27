# -*- coding: utf-8 -*-
r"""
rebatch.py —— (2026-10-20) 每批飞机数的敏感性分析: 把场景文件里的飞机按原顺序重新切成每批 n 架
    python scripts/pipeline/rebatch.py --scenario runs/dsp_1/scenario.json --size 20 --out runs/bsz20_3000_1/scenario.json

原场景是每批 10 架(继承自 STGT: 一个样本 = 连续 10 架)。这里只改分组, 飞机、出发时刻、顺序都不变:
把所有批按原顺序首尾相接, 再每 n 架切一批(最后一批可能不足 n 架), 并改写每架的 'batch' 字段。
NAMOA* 是逐架先到先服务、避开之前所有占用, 分组大小基本不影响它 -> 敏感性分析沿用原来每批 10 架的 NAMOA* 参照。
只写新文件, 不改任何已有文件。
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', required=True)
    ap.add_argument('--size', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert a.size >= 2, '每批至少 2 架'
    sc = json.load(open(a.scenario, encoding='utf-8'))
    flat = [x for b in sc['batches'] for x in b]
    ts = [float(x['t_ms']) for x in flat]
    assert all(t1 >= t0 for t0, t1 in zip(ts, ts[1:])), '原场景里飞机不是按出发时刻排的, 不能直接重切'
    new = [flat[i:i + a.size] for i in range(0, len(flat), a.size)]
    for k, b in enumerate(new):
        for x in b:
            x['batch'] = k
    out = dict(sc, batches=new, rebatch={'from': a.scenario, 'size': a.size})
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'{a.scenario}: {len(flat)} 架, {len(sc["batches"])} 批 -> 每批 {a.size} 架, {len(new)} 批 -> {a.out}')


if __name__ == '__main__':
    main()
