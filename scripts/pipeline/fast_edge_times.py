# -*- coding: utf-8 -*-
r"""
fast_edge_times.py —— 参考实现的 calculateEdgeTimes 加缓存, 结果【逐位相同】
=================================================================================
为什么: 实测 RL 每架 768 ms 里 62% 花在 database_seg.calculateEdgeTimes 上(神经网络只占 0.9%)。
        它每次都把同一条段、同一机型的 10/20 个速度剖面的运动学从头算一遍 —— 而这部分和出发时刻无关。

拆成两半(逐行对照 database_seg.py 第 16~484 行):
  静态部分(只算一次, 按 段+机型+剖面参数 缓存):
      剖面挑选 solRange、查表得到的 (时间,油,排放)、四段运动学 t1..t4、每条边落在哪一段 + 那一段的时间增量、
      每条边的进出速度
  动态部分(每次调用照原代码逐行执行):
      把边时刻平移到出发时刻 -> 查时间窗 -> 不行就原地等(holding)再试 -> 等了就补 breakaway 的时间和油
  ★ 浮点加法顺序也照抄: 原代码是 startTime+holding_timex+t1+t2+t(从左往右加),
    这里存的是增量序列 (t1, t2, t) 再从左往右加, 不是先把 t1+t2+t 合成一个数(那样末位会不同)。

忠实度: 静态部分的每个公式逐字取自 database_seg.py; 动态部分逐行照抄, 包括几处看起来奇怪的地方
        (holding_time 不按边重置、"没找到可等的窗"时 validSols 反而置 True)—— 这些都是原行为, 不"修"。
不照抄的只有: verbose 打印、segment[4]==3 时的 HOLD DEBUG 打印(只影响 stdout, 调用方本来就屏蔽了)。
没把握的情况(某条边哪一段运动学都没落进去, 原代码会沿用上一条边的值)一律退回原函数。

用法(默认不开, 不开时 SegmentModel 行为逐位不变):
    sm.enable_fast()        # (同时打开 sp_dist 按起点缓存, 见 segment_model.enable_fast)
"""
import math


class _Unsupported(Exception):
    pass


def _static_part(segment, dbEntry, weightClass, segmentEdges, multiCosts, preference, evenSelection):
    """database_seg.calculateEdgeTimes 里和出发时刻、时间窗无关的一切。公式逐字照抄。"""
    length = segment[3]
    solCount = int(len(dbEntry) / 10)

    if segment[4] != 2:  # turn
        if evenSelection == True:                                            # noqa: E712  (照抄)
            calculatedCosts = [dbEntry[solCounter] * (1) + dbEntry[solCount + solCounter] * (0) for solCounter in range(solCount)]
            calculatedCostsSorted = sorted(calculatedCosts)
            solRange = [calculatedCosts.index(calculatedCostsSorted[0])]
            calculatedCosts2 = [dbEntry[solCounter] for solCounter in range(solCount)]
            calculatedCosts3 = [dbEntry[solCount + solCounter] for solCounter in range(solCount)]
            minT = calculatedCosts2.index(min(calculatedCosts2))
            minF = calculatedCosts3.index(min(calculatedCosts3))
            if minT not in solRange:
                solRange.append(minT)
            if minF not in solRange:
                solRange.append(minF)
            costRange = max(calculatedCostsSorted) - min(calculatedCostsSorted)
            solIndexes = []
            for solIndex, calculatedCost in enumerate(calculatedCostsSorted):
                if calculatedCost >= min(calculatedCostsSorted) + ((costRange / float(max(2, multiCosts) - 1)) * (len(solIndexes) + 1)):
                    solIndexes.append(solIndex)
            for solIndex in range(multiCosts - len(solRange)):
                if solIndex > len(solIndexes) - 1:
                    break
                if calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]) not in solRange:
                    solRange.append(calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]))
            solRange = solRange[:multiCosts]
        else:
            calculatedCosts = [dbEntry[solCounter] * preference[0] + dbEntry[solCount + solCounter] * preference[1] for solCounter in range(solCount)]
            calculatedCostsSorted = sorted(calculatedCosts)
            solRange = [calculatedCosts.index(calculatedCostsSorted[i]) for i in range(multiCosts)]
    else:
        solRange = [0]

    # 每条边的累计距离: 原代码在【每个剖面】的边循环里都重算一遍, 这里只算一次。
    # 表达式逐字相同(同一个 sum(list), 含 Python 3.12+ 的补偿求和), 所以值逐位相同。
    d_ends = [sum([float(e[4]) for e in segmentEdges[0:edge_index + 1]]) for edge_index in range(len(segmentEdges))]

    profiles = []
    for solCounter in solRange:
        tempObjSeg = []
        tempPop = []
        tempExtraPop = []
        if segment[4] == 1 and segment[1] > 0:
            tempObjSeg.append(dbEntry[solCounter])
            tempObjSeg.append(dbEntry[solCount + solCounter])
            tempObjSeg.append(dbEntry[2 * solCount + solCounter])
            tempPop.append(dbEntry[3 * solCount + solCounter])
            tempPop.append(dbEntry[4 * solCount + solCounter])
            tempPop.append(dbEntry[5 * solCount + solCounter])
            tempPop.append(dbEntry[6 * solCount + solCounter])
            tempExtraPop.append(dbEntry[7 * solCount + solCounter])
            tempExtraPop.append(dbEntry[8 * solCount + solCounter])
            tempExtraPop.append(dbEntry[9 * solCount + solCounter])
        elif segment[4] == 2:
            turnFuel = 0.0
            hc = 0.0
            if weightClass == 'light':
                turnFuel = 0.0240
                hc = 20.040162574676550
            elif weightClass == 'medium':
                turnFuel = 0.1010
                hc = 9.36999999988024
            elif weightClass == 'heavy':
                turnFuel = 0.2280
                hc = 1.400000147234979
            tempObjSeg.append(length / 5.14)
            tempObjSeg.append((length / 5.14) * 2 * turnFuel)
            tempObjSeg.append((length / 5.14) * 2 * turnFuel * hc)
            tempPop.append(0.0)
            tempPop.append(0.0)
            tempPop.append(segment[3])
            tempPop.append(0.0)
            tempExtraPop.append(0.0)
            tempExtraPop.append(0.0)
            tempExtraPop.append(0.0)
        elif segment[4] == 1 and segment[1] == 0:
            tempObjSeg.append(dbEntry[solCounter])
            tempObjSeg.append(dbEntry[solCount + solCounter])
            tempObjSeg.append(dbEntry[2 * solCount + solCounter])
            tempPop.append(dbEntry[3 * solCount + solCounter])
            tempPop.append(dbEntry[4 * solCount + solCounter])
            tempPop.append(dbEntry[5 * solCount + solCounter])
            tempPop.append(dbEntry[6 * solCount + solCounter])
            tempExtraPop.append(dbEntry[7 * solCount + solCounter])
            tempExtraPop.append(dbEntry[8 * solCount + solCounter])
            tempExtraPop.append(dbEntry[9 * solCount + solCounter])
        elif segment[4] == 3:
            tempObjSeg.append(dbEntry[solCounter])
            tempObjSeg.append(dbEntry[solCount + solCounter])
            tempObjSeg.append(dbEntry[2 * solCount + solCounter])
            tempPop.append(dbEntry[3 * solCount + solCounter])
            tempPop.append(dbEntry[4 * solCount + solCounter])
            tempPop.append(dbEntry[5 * solCount + solCounter])
            tempPop.append(dbEntry[6 * solCount + solCounter])
            tempExtraPop.append(dbEntry[7 * solCount + solCounter])
            tempExtraPop.append(dbEntry[8 * solCount + solCounter])
            tempExtraPop.append(dbEntry[9 * solCount + solCounter])
        else:
            tempObjSeg.append(length / 5.14)
            tempObjSeg.append(0.0)
            tempObjSeg.append(0.0)
            tempPop.append(0.0)
            tempPop.append(0.0)
            tempPop.append(0.0)
            tempPop.append(0.0)
            tempExtraPop.append(0.0)
            tempExtraPop.append(0.0)
            tempExtraPop.append(0.0)

        d4 = length - (tempPop[1] + tempPop[2] + tempExtraPop[0])
        d3 = tempExtraPop[0]
        d2 = tempPop[2]
        d1 = tempPop[1]
        initial_speed = segment[1]
        a1 = tempPop[0]
        a2 = tempExtraPop[1]
        a3 = 0.98
        if a1 == 0.0:
            t1 = 0.0
        else:
            t1 = (-2 * initial_speed + math.sqrt(4 * (initial_speed ** 2) + 8 * a1 * d1)) / (2 * a1)
        sp_f = initial_speed + a1 * t1
        t2 = d2 / sp_f
        if a2 == 0.0 and d3 == 0.0:
            t3 = 0
        elif a2 == 0.0 and d3 != 0.0:
            cs = initial_speed + a1 * t1 + a2 * t2
            t3 = d3 / cs
        else:
            abs1 = 4 * (sp_f ** 2) - 8 * a2 * d3
            if (abs(abs1) < 0.01):
                abs1 = 0.0
            t3 = (2 * sp_f - math.sqrt(max(abs1, 0.0))) / (2 * a2)
        sp_f4 = sp_f - a2 * t3
        # (原代码在这里算 t4, 但 t4 只进 t=t1+t2+t3+t4, 而那个 t 在边循环里马上被覆盖、从不被用; 不需要)

        # ---- 每条边: 落在哪一段, 该段的时间增量序列(保持原加法顺序), 进出速度 ----
        edges = []
        v_start_edge = initial_speed
        for edge_index, edge in enumerate(segmentEdges):
            d_end = d_ends[edge_index]
            if d_end <= d1:
                if (a1 == 0):
                    t = 0.0
                else:
                    t = (-2 * initial_speed + math.sqrt(4 * ((initial_speed ** 2)) + 8 * a1 * d_end)) / (2 * a1)
                add = (t,)                                   # startTime+holding_timex+t
                v_end_edge = initial_speed + a1 * t
            elif d_end > d1 and d_end <= (d1 + d2):
                t = ((d_end - d1) / sp_f)
                add = (t1, t)                                # startTime+holding_timex+t1+t
                v_end_edge = sp_f
            elif d_end > (d1 + d2) and d_end <= (d1 + d2 + d3):
                d_remain = d_end - (d1 + d2)
                if a2 == 0.0 and d_remain == 0.0:
                    t = 0
                elif a2 == 0.0 and d_remain != 0.0:
                    cs = initial_speed + a1 * t1 + a2 * t2
                    t = d_remain / cs
                else:
                    abs1 = 4 * (sp_f ** 2) - 8 * a2 * d_remain
                    if (abs(abs1) < 0.01):
                        abs1 = 0.0
                    t = (2 * sp_f - math.sqrt(max(abs1, 0.0))) / (2 * a2)
                add = (t1, t2, t)                            # startTime+holding_timex+t1+t2+t
                v_end_edge = sp_f - a2 * t
            elif d_end > (d1 + d2 + d3):
                d_remain = d_end - (d1 + d2 + d3)
                if segment[4] == 2:
                    t = 0
                elif (a3 == 0.0 and d_remain == 0.0):
                    t = 0.0
                elif (a3 == 0.0 and d_remain != 0.0):
                    ls = initial_speed + a1 * t1 - a2 * t3
                    t = d_remain / ls
                elif segment[2] == 0.0:
                    t = sp_f4 / a3
                else:
                    abs1 = 4 * ((sp_f4 ** 2)) - 8 * a3 * d_remain
                    if (abs(abs1) < 0.01):
                        abs1 = 0.0
                    t = (2 * sp_f4 - math.sqrt(max(abs1, 0.0))) / (2 * a3)
                add = (t1, t2, t3, t)                        # startTime+holding_timex+t1+t2+t3+t
                v_end_edge = sp_f4 - a3 * t
            else:
                raise _Unsupported('边没落进任何一段(原代码会沿用上一条边的值) -> 退回原函数')
            edges.append((edge[0], edge[1], edge[2], add, v_start_edge, v_end_edge))
            v_start_edge = v_end_edge
        profiles.append((tempObjSeg, tempPop, tempExtraPop, edges))
    return solRange, profiles


class EdgeTimeCache:
    """可调用对象, 签名和 calculateEdgeTimes 完全一样。静态部分按键缓存, 动态部分每次逐行执行。"""

    def __init__(self, G, fallback):
        self.G = G
        self.fallback = fallback            # 原函数(database_seg.calculateEdgeTimes)
        self._st = {}
        self._attr = {}                     # (u,v) -> networkx 的边属性 dict(同一个对象, 读 ['tw'] 永远是最新的)
        self.hits = self.misses = self.fallbacks = 0

    def _edge_attr(self, u, v):
        d = self._attr.get((u, v))
        if d is None:
            d = self.G[u][v]                # 边不存在时这里抛 KeyError, 和原代码一样(调用方会 catch)
            self._attr[(u, v)] = d
        return d

    def __call__(self, startTime, segment, dbEntry, weightClass, segmentEdges, G, multiCosts, preference,
                 evenSelection, pathEdges, holding_enabled):
        if G is not self.G:
            self.fallbacks += 1
            return self.fallback(startTime, segment, dbEntry, weightClass, segmentEdges, G, multiCosts, preference,
                                 evenSelection, pathEdges, holding_enabled)
        key = (tuple((e[0], e[1], e[2], e[4]) for e in segmentEdges), tuple(segment), tuple(dbEntry),
               weightClass, multiCosts, tuple(preference), evenSelection)
        st = self._st.get(key)
        if st is None:
            try:
                st = _static_part(segment, dbEntry, weightClass, segmentEdges, multiCosts, preference, evenSelection)
            except _Unsupported:
                st = False
            except Exception:
                st = False                  # 原函数会怎么报错就让它怎么报错: 交给原函数
            self._st[key] = st
            self.misses += 1
        else:
            self.hits += 1
        if st is False:
            self.fallbacks += 1
            return self.fallback(startTime, segment, dbEntry, weightClass, segmentEdges, G, multiCosts, preference,
                                 evenSelection, pathEdges, holding_enabled)
        solRange, profiles = st
        refs = [self._edge_attr(e[1], e[2]) for e in segmentEdges]

        objSeg = []
        pop = []
        extrapop = []
        validSols = []
        edgeTimes = {e[0]: [] for e in segmentEdges}
        for (sObj, sPop, sExtra, edges) in profiles:
            objSeg.append(list(sObj))
            pop.append(list(sPop))
            extrapop.append(list(sExtra))
            # ---- 以下逐行照抄 database_seg.py 第 292~481 行 ----
            holding_timex = -1
            holding_times = [0]
            holding_time = 0
            t_start = startTime
            t_end = startTime
            validSols.append(True)
            while holding_timex < 0 or validSols[-1] == False and holding_timex < 300:   # noqa: E712
                holding_timex = max((holding_timex, 0))
                holding_timex += max(holding_times)
                t_start = startTime + holding_timex
                t_end = startTime + holding_timex
                holding_times = [0]
                for (eid, _u, _v, add, vs, ve), ref in zip(edges, refs):
                    te = startTime + holding_timex
                    for a in add:
                        te = te + a
                    t_end = te
                    if t_start > t_end:
                        raise ValueError('t_start>t_end')
                    if holding_timex == 0:
                        edgeTimes[eid].append([t_start, t_end, vs, ve])
                    else:
                        edgeTimes[eid][-1] = [t_start, t_end, vs, ve]
                    timeWindow = ref['tw']
                    valid = False
                    for tw in timeWindow:
                        if tw[0] >= t_start and abs(tw[1] - tw[0]) >= abs(t_end - t_start):
                            holding_time = abs(tw[0] - t_start)
                        if t_start >= tw[0] and t_end <= tw[1]:
                            valid = True
                            holding_time = 0
                            break
                    if eid in pathEdges and valid == False:                            # noqa: E712
                        print('twedge', eid, t_start, t_end, timeWindow, valid)
                    if holding_time > 0:
                        holding_times.append(holding_time + 0.1)
                    t_start = t_end
                    if valid == False:                                                 # noqa: E712
                        validSols[-1] = False
                if max(holding_times) == 0:
                    validSols[-1] = True
                if holding_enabled == False:                                           # noqa: E712
                    break
            if holding_timex > 0:
                if weightClass == 'medium':
                    idleFuel = 0.1524
                    breakaway_fuel = 3.92 - 0.46
                    breakaway_time = 5.35 - 2.73
                elif weightClass == 'heavy':
                    idleFuel = 0.3266
                    breakaway_fuel = 11.14 - 2.97
                    breakaway_time = 5.35 - 2.44
                objSeg[-1][0] += holding_timex + breakaway_time
                objSeg[-1][1] += (idleFuel * holding_timex) + breakaway_fuel
        return objSeg, pop, extrapop, validSols, edgeTimes, list(solRange)
