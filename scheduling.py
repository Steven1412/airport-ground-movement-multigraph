from mo_astar import airportNamoa
from mo_astar import Namoa
from mo_astar import airportNamoa_kqpptw
from mo_astar import airportNamoa_sim
from mo_astar import airportNamoa_sim2
from mo_astar import Backtrack
from mo_astar import BacktrackSeg
#from mo_astar import BacktrackSG
import networkx as nx
from gm_parse import gm_parser
from gm_parse import gm_parser1
from gm_parse import gm_parser2
from landmarks import turnParser
from database import readDbase
from database import calculateTurnFuel
#from plot import plot_SG
#from plot import plot_route
#from plot import plot_routes
import time
import cProfile
from heur import readDict
from heur2x import readDict2
# from sets import Set
from landmarks import writeSegments
from landmarks_kqpptw import writeSegments_kqpptw
from landmarks_kqpptw import writeSegments_sim
from conflicting_edges import readConflictingEdges
import ast
import random
from mo_astar import reconstruct_route
import math, copy

import sys

from plot import plot_routes


def buildEdgeSuccessors(edges):
    EdgeSuccessors = {}
    for edge1 in edges:
        for edge2 in edges:
            if edge1 == edge2:
                continue
            if edge1[1] in edge2[1:3] or edge1[2] in edge2[1:3]:
                if edge1[0] in EdgeSuccessors:
                    EdgeSuccessors[edge1[0]].append(edge2)
                else:
                    EdgeSuccessors[edge1[0]]=[edge2]
    return EdgeSuccessors

def adjustTimeWindows(timeWindows,edgeTime):
    newTimeWindows = []
    for timeWindow in timeWindows:
        #print edgeTime,timeWindow
        if edgeTime[0]>=timeWindow[0] and edgeTime[1]<=timeWindow[1]:
            #create two new intervals
            newWindow1 = [timeWindow[0],edgeTime[0]]
            newWindow2 = [edgeTime[1],timeWindow[1]]
            newTimeWindows.append(newWindow1)
            newTimeWindows.append(newWindow2)
        #elif edgeTime[0]>=timeWindow[0] and edgeTime[1]>timeWindow[1]:
            #newWindow1 = [timeWindow[0],edgeTime[0]]
            #newTimeWindows.append(newWindow1)
        #elif edgeTime[0]<timeWindow[0] and edgeTime[1]<=timeWindow[1]:
            #newWindow2 = [edgeTime[1],timeWindow[1]]
            #newTimeWindows.append(newWindow2)
        else:
            newTimeWindows.append(timeWindow)
    #remove time windows shorter than 1 s
    for timeWindow in newTimeWindows:
        if (timeWindow[1]-timeWindow[0])<=1:
            newTimeWindows.remove(timeWindow)
    return newTimeWindows

def read_path_edges(filename):
    path_edges={}
    for index,line in enumerate(open(filename)):
        if 'Scheduling aircraft' in line:
            buf=line.split(' ')
            ac_id=buf[4]
            
            
        if 'pathEdges' in line:
            path=ast.literal_eval(line[10:])
            path_edges[ac_id]=path    
    return path_edges

def EvaluateRouteConfiProfit(route, aircraft, scenarios, conflevel, constant_speeds, nodes, edges, Gs, multiCosts, preference, evenSelection, rwy_holding_edges, pathEdges, verbose=True):
    """
    添加详细debug的版本
    """
    
    # ============================================
    # DEBUG: 函数入口信息
    # ============================================
    print(f"\n{'='*80}")
    print(f"[DEBUG] EvaluateRouteConfiProfit - START")
    print(f"{'='*80}")
    print(f"Aircraft ID: {aircraft[0]}")
    print(f"Aircraft Type: {aircraft[1]}")
    print(f"Start Node: {aircraft[2]}")
    print(f"End Node: {aircraft[3]}")
    print(f"Start Time: {aircraft[4]}")
    print(f"Route: {route[:10] if len(route) > 10 else route}... (length={len(route)})")
    print(f"Scenarios: {scenarios}")
    print(f"MultiCosts: {multiCosts}")
    print(f"PathEdges: {pathEdges[:5] if len(pathEdges) > 5 else pathEdges}...")
    
    # calculate the CCP taxi time
    taxitimes = []
    new_routes = []
    
    for scenario_index in range(scenarios):
        print(f"\n{'-'*80}")
        print(f"[DEBUG] Processing Scenario {scenario_index + 1}/{scenarios}")
        print(f"{'-'*80}")
        
        # 构建dbase
        dbase_constant = {x: constant_speeds[scenario_index] for x in range(0, 5000)}
        dbases = {'medium': {'straight': dbase_constant, 'breakaway': dbase_constant, 'hold': dbase_constant}}
        dbases['heavy'] = {'straight': dbase_constant, 'breakaway': dbase_constant, 'hold': dbase_constant}
        
        print(f"Constant speed: {constant_speeds[scenario_index]}")
        print(f"Graph edges: {Gs[scenario_index].number_of_edges()}")
        
        # ============================================
        # DEBUG: 调用reconstruct_route前
        # ============================================
        print(f"\n[DEBUG] Calling reconstruct_route...")
        print(f"  Route length: {len(route)}")
        print(f"  Aircraft start time: {aircraft[4]}")
        
        try:
            taxitime, new_route = reconstruct_route(
                route, aircraft, dbases, nodes, edges, 
                Gs[scenario_index], multiCosts, preference, 
                evenSelection, rwy_holding_edges, pathEdges, verbose
            )
            
            print(f"[DEBUG] reconstruct_route returned:")
            print(f"  Taxitime: {taxitime}")
            print(f"  New route length: {len(new_route) if new_route else 0}")
            
        except Exception as e:
            print(f"[ERROR] reconstruct_route raised exception: {e}")
            import traceback
            traceback.print_exc()
            taxitime = []
            new_route = None
        
        # ============================================
        # DEBUG: 检查是否找到路径
        # ============================================
        if len(taxitime) == 0:
            print(f"\n[WARNING] No path found in scenario {scenario_index}!")
            print(f"[DEBUG] Attempting extensions...")
            
            original_time = aircraft[4][0]
            
            for extension in range(1, 40):
                extension_seconds = extension * 60
                print(f"\n  [EXTENSION {extension}] Extending by {extension_seconds}s")
                
                # 扩展时间
                aircraft[4] = [int(original_time) + extension_seconds] * 3
                print(f"    New start time: {aircraft[4]}")
                
                # 重试
                try:
                    taxitime, new_route = reconstruct_route(
                        route, aircraft, dbases, nodes, edges,
                        Gs[scenario_index], multiCosts, preference,
                        evenSelection, rwy_holding_edges, pathEdges, verbose
                    )
                    
                    print(f"    Result: taxitime={taxitime}, route_len={len(new_route) if new_route else 0}")
                    
                except Exception as e:
                    print(f"    [ERROR] Exception during retry: {e}")
                    taxitime = []
                    new_route = None
                
                if len(taxitime) > 0:
                    print(f"  [SUCCESS] Found path with {extension_seconds}s extension")
                    taxitime[0] += extension_seconds
                    break
            else:
                # 所有扩展都失败
                print(f"\n[CRITICAL] No path found after 40 extensions!")
                print(f"[DEBUG] Detailed failure info:")
                print(f"  Aircraft: {aircraft}")
                print(f"  Route: {route}")
                print(f"  Start node: {aircraft[2]}")
                print(f"  End node: {aircraft[3]}")
                print(f"  Graph: {Gs[scenario_index].number_of_nodes()} nodes, {Gs[scenario_index].number_of_edges()} edges")
                
                # 检查路径可达性
                import networkx as nx
                if nx.has_path(Gs[scenario_index], aircraft[2], aircraft[3]):
                    print(f"  [INFO] NetworkX confirms path EXISTS")
                    shortest = nx.shortest_path(Gs[scenario_index], aircraft[2], aircraft[3])
                    print(f"  [INFO] Shortest path length: {len(shortest)} nodes")
                else:
                    print(f"  [CRITICAL] NetworkX confirms NO PATH exists!")
                
                print(f"\n[ABORT] Quitting due to path failure")
                xxx  # 原来的错误触发
                break
        else:
            print(f"[SUCCESS] Path found in scenario {scenario_index}")
            print(f"  Taxitime: {taxitime}")
        
        taxitimes.append(taxitime)
        new_routes.append(copy.deepcopy(new_route))
    
    # ============================================
    # DEBUG: 排序和返回
    # ============================================
    print(f"\n{'-'*80}")
    print(f"[DEBUG] All scenarios processed")
    print(f"{'-'*80}")
    print(f"Taxitimes before sort: {taxitimes}")
    
    taxitimes.sort(key=lambda x: x[0])
    print(f"Taxitimes after sort: {taxitimes}")
    
    indexdouble = scenarios * conflevel
    print(f"Index calculation: scenarios={scenarios}, conflevel={conflevel}, indexdouble={indexdouble}")
    
    if indexdouble == 0:
        print(f"[RETURN] Returning first taxitime: {taxitimes[0]}")
        print(f"{'='*80}\n")
        return taxitimes[0], new_routes[0], new_routes
    
    selected_index = int(math.ceil(indexdouble) - 1)
    print(f"[RETURN] Returning index {selected_index}: {taxitimes[selected_index]}")
    print(f"{'='*80}\n")
    
    return taxitimes[selected_index], new_routes[selected_index], new_routes


def namoa_scheduling(aircrafts,costsOnly=False):
    ##initialisation**************************************
    stime=time.time()
    angles, nodes, edges = gm_parser('data/hkg.out','data/hkg_angles.txt')
    #angles, nodes, edges = gm_parser('data/hkg_network_post.txt','data/hkg_angles.txt')

    print('aircrafts', aircrafts)
    turns=turnParser('data/hkg_turns.txt')
    #dbase= readDbase('data/dbase_hkg_medium.txt')
    dbases={'medium':{'straight':readDbase('data/dbase_hkg_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg_hold_medium.txt')}}
    dbases['heavy']={'straight':readDbase('data/dbase_hkg_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')}
    edges2=[e for e in edges if e[5]!='runway']
    edgeSuccessors=buildEdgeSuccessors(edges2)
    turns_flat = set([val for turn in turns for val in turn[0]])
    segmentDict=writeSegments(nodes,edges2,turns_flat,edgeSuccessors)
    conflictingEdges=readConflictingEdges('hkg_conflicting_edges.txt')
    xedges={}
    for edge in edges:
        xedges[edge[0]] = edge
    #construct NX graph
    G=nx.DiGraph()
    for edge in edges:
        if edge[5] != 'runway':
            #for testing
            if edge[0]=='2058':
                
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
            else:
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))

    #H = {'s':(3,3),'n1':(2,2),'n2':(2,2),'n3':(1,1),'n4':(1,1),'n5':(1,1),'n6':(0,0),'gama':(0,0)}
    #H = {'s':(0,0),'n1':(0,0),'n2':(0,0),'n3':(0,0),'n4':(0,0),'n5':(0,0),'n6':(0,0),'gama':(0,0)} 

    #read heuristics from file;
    heurDict=readDict('heur.csv')
    #heurDict2=readDict('heur_h2.csv')
    #for h in heurDict2:
        #for hh in heurDict2[h]:
            #heurDict[h][hh]=heurDict2[h][hh]
    etime=time.time()
    print('initialisation time (s):', etime-stime)
    ##core algorithm**************************************
    runTimes=[]
    numSols=[]
    returnCosts=[]
    selectedPaths=[]
    for aircraft in aircrafts[:1]:
        startNode=aircraft[2]
        endNode=aircraft[3]
        H=heurDict[endNode]
        #H={}
        #for node in nodes:
            #length=nx.shortest_path_length(G,source=node,target=endNode,weight='length')
            
            #H[node[0]]=(0,0)
            #H[node]=(calculateTurnFuel(length,'medium')[0],calculateTurnFuel(length,'medium')[1])
            #print 'len', H[node]
        print('Scheduling aircraft',aircraft[1], 'id', aircraft[0],'startNode', startNode, 'endNode',endNode)
        stime=time.time()
        #SG,Costs,Goaln = Namoa(G,H,'2448','1247',verbose=False)
        SG,Costs,Goaln = airportNamoa(G,H,aircraft,nodes,edges, turns,dbases,edgeSuccessors,startNode,endNode,segmentDict,verbose=False)
        #cProfile.run('airportNamoa(G,H,aircraft,nodes,edges, turns,dbases,edgeSuccessors,startNode,endNode,segmentDict,verbose=False)')
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        #print 'final SG', SG.edges(data=True)
        print('COSTS', len(Costs), Costs)
        #print 'Goaln', Goaln
        #plot_SG(nodes, edges,SG)
        if len(Costs)==0:
            print('No path found!')
            break
        if costsOnly==True:
            returnCosts.append(Costs)
        #import matplotlib.pyplot as plt
        #nx.draw_random(G)
        #plt.show()
        
        paths= BacktrackSeg(SG, G,startNode,endNode, Costs,verbose=False)
        numSols.append(len(Costs))
        #if len(paths)>3:
            #print 'xxx', aircraft[0]
        plot_paths=[]
        
        for i,path in enumerate(paths):
            print('path', path)
            #plot_paths.append([[seg[0],seg[1]] for seg in path])
            #plot_route(nodes,edges,[[seg[0],seg[1]] for seg in path],str(i))
            #for segment in path:
                #print 'objseg', segment[0], segment[1], segment[2]['obj']
        #plot_routes(nodes,edges,plot_paths,'all')
        print('plot_paths', plot_paths)
        #reserve the one route, in this case the last one
        selectedPaths.append(path)
        print('reserving path with cost', path[-1][2]['c'])
        conflicting_threshold=-1 #distance in m, -1 to turn off
        pathEdges=[e  for segment in path for e in list(segment[2]['et'].keys())]
        print('pathEdges', pathEdges)
        for segment in path:
            edgeTimes=segment[2]['et']
            #print 'edgeTimes', edgeTimes
            for edgeId in edgeTimes:
                edgeTime=edgeTimes[edgeId][0]            
                #go through conflicting_edges and reserve edges that are nearer than threshold and not in path
                for edgeId2 in conflictingEdges[edgeId]:
                    if conflictingEdges[edgeId][edgeId2]<=conflicting_threshold and edgeId2 not in pathEdges:
                        print('reserving conflicting edge', edgeId2)
                        edge=xedges[edgeId2]
                        timeWindows=G[edge[1]][edge[2]]['tw']
                        G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        
                        
                edge=xedges[edgeId]
            
                

                timeWindows=G[edge[1]][edge[2]]['tw']
                print('edge', edgeId)
                #print 'timeWindows', timeWindows
                print('edgeTime', edgeTime)
                G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                print('newTimeWindows', G[edge[1]][edge[2]]['tw'])
        
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        runTimes.append(etime-stime)
    return selectedPaths,returnCosts,runTimes, numSols


def diagnose_scheduling_issue(G, aircrafts, test_limit=10):
    """
    诊断scheduling为什么卡在某些节点
    """
    print("\n" + "="*80)
    print("SCHEDULING DIAGNOSTIC MODE")
    print("="*80)
    
    # 检查图的基本信息
    print(f"\nGraph info after construction:")
    print(f"  Nodes: {G.number_of_nodes()}")
    print(f"  Edges: {G.number_of_edges()}")
    
    # 检查前N架航班
    print(f"\nChecking path reachability for first {test_limit} aircraft:")
    print(f"\n{'ID':<6} {'Type':<10} {'Start':<8} {'End':<8} {'HasPath':<10} {'Diagnosis'}")
    print("-"*100)
    
    for i, aircraft in enumerate(aircrafts[:test_limit], 1):
        aircraft_id = aircraft[0]
        aircraft_type = aircraft[1]
        start_node = aircraft[2]
        end_node = aircraft[3]
        
        # 检查节点是否在图中
        start_in_graph = start_node in G.nodes()
        end_in_graph = end_node in G.nodes()
        
        if not start_in_graph:
            diagnosis = f"[ERROR] Start node {start_node} not in graph"
            has_path = False
        elif not end_in_graph:
            diagnosis = f"[ERROR] End node {end_node} not in graph"
            has_path = False
        else:
            # 检查NetworkX路径
            import networkx as nx
            has_path = nx.has_path(G, start_node, end_node)
            
            if has_path:
                path = nx.shortest_path(G, start_node, end_node)
                diagnosis = f"[OK] Path exists, length={len(path)} nodes"
            else:
                # 详细诊断为什么没路径
                out_edges = list(G.out_edges(start_node))
                in_edges = list(G.in_edges(end_node))
                
                diagnosis = f"[FAIL] No path: start_out_degree={len(out_edges)}, end_in_degree={len(in_edges)}"
                
                if len(out_edges) == 0:
                    diagnosis += " [start isolated]"
                if len(in_edges) == 0:
                    diagnosis += " [end isolated]"
        
        path_status = "YES" if has_path else "NO"
        print(f"{aircraft_id:<6} {aircraft_type:<10} {start_node:<8} {end_node:<8} {path_status:<10} {diagnosis}")
        
        # 如果终点是1952，额外检查
        if end_node == '1952':
            print(f"\n  [SPECIAL] Detected endpoint 1952, extra diagnostics:")
            print(f"    Node 1952 in graph: {end_node in G.nodes()}")
            
            if end_node in G.nodes():
                in_edges_1952 = list(G.in_edges('1952'))
                out_edges_1952 = list(G.out_edges('1952'))
                
                print(f"    In-degree: {len(in_edges_1952)}")
                print(f"    Out-degree: {len(out_edges_1952)}")
                
                if len(in_edges_1952) > 0:
                    print(f"    In-edges details:")
                    for from_n, to_n in in_edges_1952[:5]:
                        edge_data = G[from_n][to_n]
                        print(f"      {from_n} -> 1952: tw={edge_data.get('tw', 'N/A')}, c={edge_data.get('c', 'N/A')}")
                
                # 检查从起点能否到达1952的前驱节点
                if len(in_edges_1952) > 0 and has_path == False:
                    print(f"\n    Checking paths from {start_node} to 1952's predecessors:")
                    for from_n, to_n in in_edges_1952[:3]:
                        can_reach_predecessor = nx.has_path(G, start_node, from_n)
                        status = "YES" if can_reach_predecessor else "NO"
                        print(f"      {start_node} -> {from_n}: {status}")
                        
                        # 如果能到前驱但到不了1952，检查边的时间窗口
                        if can_reach_predecessor:
                            edge_data = G[from_n][to_n]
                            print(f"        Edge {from_n}->1952 time window: {edge_data.get('tw', 'N/A')}")
    
    print("\n" + "="*80)
    print("Diagnostic complete, continuing normal scheduling...")
    print("="*80 + "\n")

def kqpptw_comp_scheduling(name,nodes,edges,aircrafts,dbases,heurDict,conflictingEdges,multiCosts=1,preference=[0,0,0],evenSelection=False,rwyEdges={},rwyExits={},costsOnly=False,path_edges=[],route_to_follow=[],prebuilt_G=None,locked_time_windows=None):  # ← 新增参数：锁定的时间窗口字典  # ← ← ← 修改1:添加这个参数
    """
    Namoa routing and scheduling algorithm for comparison with k-QPPTW. 
    Implements turn segment creation (>30 deg) according to k-QPPTW in landmarks.py and mo_astar.py
    """
    
    import networkx as nx  # ← 加这行
    
    ##initialisation**************************************
    holding_enabled=True
    print('This is kqpptw_comp_scheduling for',name,'. multiCosts=',multiCosts,', preference=',preference, 'evenSelection=', evenSelection, ', holding_enabled=', holding_enabled)
    stime=time.time()
    

    edges2=[e for e in edges if e[5]!='runway']
    edgeSuccessors=buildEdgeSuccessors(edges2)
    segmentDict=writeSegments_kqpptw(nodes,edges2,[],edgeSuccessors)
    #heurDict2=readDict('heur_h2.csv')
    #for h in heurDict2:
        #for hh in heurDict2[h]:
            #heurDict[h][hh]=heurDict2[h][hh]    
    xedges={}
    for edge in edges:
        xedges[edge[0]] = edge
    #construct NX graph
    G=nx.DiGraph()
    for edge in edges:
        if edge[5] != 'runway':
            #block tws outside of route_to_follow
            if len(route_to_follow)>0 and edge[0] not in route_to_follow:
                
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,1.0]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,1.0]],length=float(edge[4]))
            else:
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))

    #H = {'s':(3,3),'n1':(2,2),'n2':(2,2),'n3':(1,1),'n4':(1,1),'n5':(1,1),'n6':(0,0),'gama':(0,0)}
    #H = {'s':(0,0),'n1':(0,0),'n2':(0,0),'n3':(0,0),'n4':(0,0),'n5':(0,0),'n6':(0,0),'gama':(0,0)} 
    #reserve rwyEdges for arrivals
    
    
    # ============ 新增：应用prebuilt_G或locked_time_windows ============
    if prebuilt_G is not None:
        print('>>> 使用预先构建的图G（已锁定时间窗口）')
        G = prebuilt_G
    elif locked_time_windows is not None:
        print(f'>>> 应用 {len(locked_time_windows)} 条锁定的时间窗口')
        for (from_node, to_node), tw in locked_time_windows.items():
            if G.has_edge(from_node, to_node):
                G[from_node][to_node]['tw'] = tw
    # ==================================================================
    
    # ========== 插入诊断代码 ==========
    diagnose_scheduling_issue(G, aircrafts, test_limit=10) ###新加的
    # ==================================
    
    
    #print 'rwyEdges', rwyEdges
    for aircraft in aircrafts:
        if aircraft[1] == 'arrival' and rwyExits != {}:
            #print aircraft
            #figure out rwy
            for rwy in rwyExits:
                
                if int(aircraft[2]) in rwyExits[rwy]:
                    #reserve rwyEdges 60 s before arrival time
                    edgeTime=[int(aircraft[4][0])-60,int(aircraft[4][0])]
                    for edgeId in rwyEdges[rwy]:
                        edge=xedges[str(edgeId)]
                        timeWindows=G[edge[1]][edge[2]]['tw']
                        G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        #print G[edge[1]][edge[2]]['tw']
                        if edge[1] in G[edge[2]]:
                            G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)                     
                    #print rwy
                    break
            else:
                pass
                #print('no matching rwy for', aircraft)
                #raise KeyError('no matching rwy')
    
    etime=time.time()
    print('initialisation time (s):', etime-stime)
    ##core algorithm**************************************
    runTimes=[]
    numSols=[]
    returnCosts=[]
    selectedPaths=[]
    
    edge_length_dict = {}                              # ← 加在这里
    for edge in edges:                                # ← 
        edge_length_dict[edge[0]] = float(edge[4])             # ← 
        
    for aircraft in aircrafts[:]:
        #if aircraft[0]=='321':
            #multiCosts=2
            #print('multiCosts=',multiCosts)
        #else:
            #multiCosts=1
            
        startNode=aircraft[2]
        endNode=aircraft[3]
        H=heurDict[endNode]
        if aircraft[0] in path_edges:
            pathEdges=path_edges[aircraft[0]]
        else:
            pathEdges=[]        
        #H={}
        #for node in nodes:
            #length=nx.shortest_path_length(G,source=node,target=endNode,weight='length')
            
            #H[node[0]]=(0,0)
            #H[node]=(calculateTurnFuel(length,'medium')[0],calculateTurnFuel(length,'medium')[1])
            #print 'len', H[node]
        print('Scheduling aircraft',aircraft[1], 'id', aircraft[0],'startNode', startNode, 'endNode',endNode, 'multiCosts', multiCosts)
        
        # 在 for aircraft in aircrafts 循环中，Namoa调用前添加：

        # ← ← ← 在这里添加诊断heuristic有没有问题
        print(f"\n[DIAGNOSTIC] Checking heuristic for endNode {endNode}:")
        if endNode in heurDict:
            H = heurDict[endNode]
            print(f"  Heuristic dict exists for {endNode}")
            print(f"  Sample heuristic values (first 5 nodes):")
            for i, (node, h_val) in enumerate(H.items()):
                if i < 5:
                    print(f"    {node}: {h_val}")
    
            # 检查startNode的heuristic
            if startNode in H:
                print(f"  Heuristic from {startNode} to {endNode}: {H[startNode]}")
            else:
                print(f"  [WARNING] startNode {startNode} not in heuristic dict!")
        else:
            print(f"  [ERROR] endNode {endNode} not in heurDict!")
            print(f"  Available endNodes in heurDict: {list(heurDict.keys())[:10]}")

        print(f"\n[DIAGNOSTIC] Checking aircraft time:")
        print(f"  start_time: {aircraft[4]}")
        print(f"  end_time: {aircraft[5] if len(aircraft) > 5 else 'N/A'}")

        print(f"\n[DIAGNOSTIC] Calling Namoa...")
        # 然后继续原来的Namoa调用
        
        # ============================================
        # 在airportNamoa_kqpptw调用处加debug
        # ============================================
        
        # 找到调用airportNamoa_kqpptw的地方（在kqpptw_comp_scheduling函数中）
        print(f"\n[DEBUG] Calling airportNamoa_kqpptw...")
        print(f"  Start: {startNode}, End: {endNode}")
        print(f"  H[startNode]: {H.get(startNode, 'NOT FOUND')}")
        print(f"  MultiCosts: {multiCosts}")
        
        stime=time.time()
        
        #SG,Costs,Goaln = Namoa(G,H,'2448','1247',verbose=False)
        SG,Costs,Goaln = airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,preference,evenSelection,pathEdges=pathEdges,holding_enabled=holding_enabled,verbose=False)
        
        # 修正：SG是DiGraph，不是列表
        print(f"\n[DEBUG] airportNamoa_kqpptw returned:")
        print(f"  SG type: {type(SG)}")
        
        if isinstance(SG, nx.DiGraph):
            print(f"  SG is a DiGraph")
            print(f"  SG nodes: {SG.number_of_nodes()}")
            print(f"  SG edges: {SG.number_of_edges()}")
            
            # 获取路径（从startNode到endNode的路径）
            if SG.number_of_nodes() > 0:
                try:
                    # 尝试找路径
                    path = nx.shortest_path(SG, startNode, Goaln)
                    print(f"  Path from {startNode} to {Goaln}: {len(path)} nodes")
                    print(f"  Path (first 10 nodes): {path[:10]}")
                except Exception as e:
                    print(f"  Could not extract path from SG: {e}")
                    print(f"  SG nodes (first 10): {list(SG.nodes())[:10]}")
            else:
                print(f"  SG is empty (no nodes)")
        else:
            print(f"  SG length: {len(SG) if SG else 0}")
        
        print(f"  Costs: {Costs}")
        print(f"  Goaln: {Goaln}")
        
        if not SG or (isinstance(SG, nx.DiGraph) and SG.number_of_nodes() == 0):
            print(f"\n[CRITICAL] airportNamoa_kqpptw returned EMPTY graph!")
        elif isinstance(SG, nx.DiGraph) and SG.number_of_nodes() > 0:
            print(f"\n[SUCCESS] airportNamoa_kqpptw found solution graph with {SG.number_of_nodes()} nodes")
        
        print(f"\n[DEBUG] Checking if endNode {endNode} is in SG...")
        
        if isinstance(SG, nx.DiGraph):
            if endNode in SG.nodes():
                print(f"  [OK] {endNode} IS in SG nodes")
                
                # 检查到1952的入边
                in_edges = list(SG.in_edges(endNode))
                print(f"  In-edges to {endNode}: {len(in_edges)}")
                
                if len(in_edges) > 0:
                    print(f"  First 5 in-edges: {in_edges[:5]}")
                    
                    # 检查这些边的cost
                    for from_node, to_node in in_edges[:3]:
                        if SG.has_edge(from_node, to_node):
                            edge_data = SG[from_node][to_node]
                            print(f"    {from_node} -> {to_node}: {edge_data}")
                else:
                    print(f"  [WARNING] {endNode} in SG but has NO in-edges")
                    print(f"  -> Node was added but never reached")
            else:
                print(f"  [FAIL] {endNode} NOT in SG nodes")
                print(f"  -> Search never reached the goal node")
                print(f"  -> All paths to goal were pruned/infeasible")
                
                # 检查距离1952最近的节点
                print(f"\n  [DEBUG] Checking nodes closest to {endNode}...")
                
                # 在原始图G中找到1952的前驱
                if endNode in G.nodes():
                    predecessors = list(G.predecessors(endNode))
                    print(f"  In original graph G, {endNode} has {len(predecessors)} predecessors")
                    
                    # 检查这些前驱是否在SG中
                    for pred in predecessors[:5]:
                        if pred in SG.nodes():
                            print(f"    [OK] Predecessor {pred} IS in SG")
                        else:
                            print(f"    [FAIL] Predecessor {pred} NOT in SG")
              
        # 检查10和22在SG中的出边
        print(f"\n[DEBUG] Checking predecessors in SG...")
        
        predecessors = ['10', '22']
        
        for pred in predecessors:
            if pred in SG.nodes():
                print(f"\n  Node {pred}:")
                out_edges = list(SG.out_edges(pred))
                print(f"    Out-edges in SG: {len(out_edges)}")
                
                if len(out_edges) > 0:
                    print(f"    First 5 out-edges: {out_edges[:5]}")
                    
                    # 检查是否有到1952的边
                    edge_to_1952 = [(f, t) for f, t in out_edges if t == endNode]
                    
                    if len(edge_to_1952) > 0:
                        print(f"    [OK] Has edge to {endNode}: {edge_to_1952}")
                    else:
                        print(f"    [FAIL] NO edge to {endNode}")
                        print(f"    -> Edge {pred} -> {endNode} was NOT expanded")
                        print(f"    -> This is why search stopped")
                        
                        # 检查原始图G中是否有这条边
                        if G.has_edge(pred, endNode):
                            edge_data = G[pred][endNode]
                            print(f"    -> But edge EXISTS in original graph G:")
                            print(f"       {edge_data}")
                        else:
                            print(f"    -> Edge also NOT in original graph G")
                else:
                    print(f"    [FAIL] {pred} has NO out-edges in SG")
                    print(f"    -> Node is a dead-end in search")
            else:
                print(f"  Node {pred}: NOT in SG")
                
                
        # 检查关键边是否在segmentDict中
        print(f"\n[DEBUG] Checking if critical edges are in segmentDict...")
        
        critical_edges = [
            ('10', '1952', '963'),
            ('22', '1952', '1185')
        ]
        
        for from_node, to_node, edge_id in critical_edges:
            print(f"\n  Edge {edge_id}: {from_node} -> {to_node}")
            
            # 检查from_node是否在segmentDict中
            if from_node in segmentDict:
                print(f"    {from_node} in segmentDict: YES")
                
                # 检查这个节点的segments
                segments = segmentDict[from_node]
                print(f"    Number of segments from {from_node}: {len(segments)}")
                
                # 检查是否有segment通向to_node
                found_segment = False
                for seg in segments:
                    # seg的结构: (end_node, intermediate_node, {...})
                    if seg[0] == to_node or seg[1] == to_node:
                        found_segment = True
                        print(f"    [OK] Found segment to {to_node}: {seg[:2]}")
                        break
                
                if not found_segment:
                    print(f"    [FAIL] NO segment from {from_node} to {to_node}")
                    print(f"    -> This is why edge was not expanded!")
                    print(f"    -> segmentDict does not include this edge")
                    
            else:
                print(f"    {from_node} in segmentDict: NO")
                print(f"    -> Node not in segmentDict at all")
                
                print(f"\n[DEBUG] Checking edge types...")
        
        # 从edges找到这两条边
        xedges = {e[0]: e for e in edges}
        
        for edge_id in ['963', '1185']:
            if edge_id in xedges:
                edge = xedges[edge_id]
                print(f"\n  Edge {edge_id}:")
                print(f"    {edge[1]} -> {edge[2]}")
                print(f"    Type (index 5): {edge[5]}")
                print(f"    Specification (index 6): {edge[6] if len(edge) > 6 else 'N/A'}")
                
                if edge[5] == 'runway':
                    print(f"    [CRITICAL] This is a RUNWAY edge!")
                    print(f"    -> edges2 filters out runway edges")
                    print(f"    -> segmentDict does not include this edge")
                    print(f"    -> airportNamoa_kqpptw cannot expand to 1952")
            else:
                print(f"  Edge {edge_id}: NOT FOUND")
                
                
        # 在初始化部分后，检查segmentDict
        print(f"\n[DEBUG] Analyzing segmentDict...")
        print(f"  Total nodes in segmentDict: {len(segmentDict)}")
        print(f"  Total nodes in graph: {len(nodes)}")
        
        # 检查节点10, 22, 1952
        test_nodes = ['10', '22', '1952', '2228']
        
        for node in test_nodes:
            if node in segmentDict:
                print(f"  {node}: IN segmentDict, {len(segmentDict[node])} segments")
            else:
                print(f"  {node}: NOT in segmentDict")
        
        # 检查哪些节点在segmentDict中
        print(f"\n  First 20 nodes in segmentDict:")
        for i, node in enumerate(list(segmentDict.keys())[:20]):
            seg_count = len(segmentDict[node])
            print(f"    {node}: {seg_count} segments")
        
        # 检查10和22是否在nodes中
        node_ids = [n[0] for n in nodes]
        
        for node in ['10', '22']:
            if node in node_ids:
                print(f"\n  Node {node}: IN nodes list")
            else:
                print(f"  Node {node}: NOT in nodes list")
                print(f"  -> This explains why it's not in segmentDict")
                
                
        #cProfile.runctx('airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,verbose=False)',{'airportNamoa_kqpptw':airportNamoa_kqpptw,'G':G,'H':H,'aircraft':aircraft,'nodes':nodes,'edges':edges,'dbases':dbases,'edgeSuccessors':edgeSuccessors,'startNode':startNode,'endNode':endNode,'segmentDict':segmentDict,'multiCosts':multiCosts},{})

        #print 'Goaln', Goaln
        #plot_SG(nodes, edges,SG)
        if len(Costs)==0:
            print('No path found! Extending.')
            for extension in range(1,11):
                print('extending by', extension*60, 's')
                aircraft[4]=[int(aircraft[4][0])+extension*60]*3
                SG,Costs,Goaln = airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,preference,evenSelection,pathEdges=pathEdges,holding_enabled=holding_enabled,verbose=False)
                if len(Costs)>0:
                    break
            else:
                print('No path found! Quitting.')
                break
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        #print 'final SG', SG.edges(data=True)
        print('COSTS', len(Costs), Costs)            
        #if costsOnly==True:
            #returnCosts.append(Costs)
        #import matplotlib.pyplot as plt
        #nx.draw_random(G)
        #plt.show()
        
        paths= BacktrackSeg(SG, G,startNode,endNode, Costs,verbose=False)
        numSols.append(len(Costs))
        #if len(paths)>3:
            #print 'xxx', aircraft[0]
        plot_paths=[]
        
        for i,path in enumerate(paths):
            print('path', path)
            #plot_paths.append([[seg[0],seg[1]] for seg in path])
            #plot_route(nodes,edges,[[seg[0],seg[1]] for seg in path],str(i))
            #for segment in path:
                #print 'objseg', segment[0], segment[1], segment[2]['obj']
        # plot_routes(nodes,edges,plot_paths,'all')
        # plot_routes(nodes,edges,paths,'all')
        print('plot_paths', plot_paths)
        #reserve the one route, in this case the one with minimum obj

        
        calculatedCosts=[c[0]*preference[0]+c[1]*preference[1] for c in Costs]
        mincost=min(calculatedCosts)
        mincost_index=calculatedCosts.index(mincost)
          
        selectedPath=paths[mincost_index]        
        path=paths[mincost_index] 
        selectedPaths.append(path)
        returnCosts.append(selectedPath[-1][2]['c'])
        print('reserving path with cost', path[-1][2]['c'])
        
        
        
                # ===== 新增：提取每个segment的详细信息 =====
        print(f"\n{'='*60}")
        print(f"航班 {aircraft[0]} ({aircraft[1]}): {startNode} → {endNode}")
        print(f"总成本: 时间={path[-1][2]['c'][0]:.2f}s, 燃油={path[-1][2]['c'][1]:.2f}kg")
        print(f"{'='*60}")
        
        aircraft_snapshot = []
        
        for seg_idx, segment in enumerate(path):
            from_node = segment[0]
            to_node = segment[1]
            seg_data = segment[2]
            
            # ← 加这行调试
            print(f"DEBUG seg_data keys: {seg_data.keys()}")# ← 加这行调试
            print(f"DEBUG seg_data: {seg_data}")# ← 加这行调试
            
            # 基本信息
            seg_obj = seg_data['obj']       # (段时间, 段燃油)
            seg_et = seg_data['et']         # {edge_id: [[t_start, t_end]]}
            seg_sr = seg_data.get('sr', None)  # 选了第几个方案
            seg_edges = seg_data.get('seg', None)  # segment的边序列
            
            
            # 计算segment长度
            if seg_edges is not None:
                seg_len = sum([float(e[4]) for e in seg_edges])
                edge_ids = [e[0] for e in seg_edges]
            else:
                seg_len = None
                edge_ids = list(seg_et.keys())
            
            # 判断segment类型 不是按实际的type值分配的老版本
            #if seg_idx == 0 and aircraft[1] == 'departure':
            #    seg_type = 'breakaway'
            #elif seg_idx == len(path) - 1:
            #    seg_type = 'hold'
            #elif len(seg_et) == 1 and seg_len is not None and seg_len < 50:
            #    seg_type = 'turn'
            #else:
            #    seg_type = 'straight'
            
            # 判断segment类型，用实际的type值
            #seg_edges_data = seg_data.get('seg', None)
            #if seg_edges_data is not None:
            #    actual_type = seg_edges_data[0][4] if len(seg_edges_data) > 0 else None
            #else:
            #    actual_type = None
            #
            #type_map = {0: 'breakaway', 1: 'straight', 2: 'turn', 3: 'hold'}
            #seg_type = type_map.get(actual_type, 'unknown')
            
            
            #然后在 scheduling 提取代码里 把之前那个复杂的判断逻辑改成直接读:
            seg_type_code = seg_data.get('seg_type', None)
            type_map = {0: 'breakaway', 1: 'straight', 2: 'turn', 3: 'hold'}
            seg_type = type_map.get(seg_type_code, 'unknown')
            
            print(f"DEBUG seg_type_code: {seg_type_code}")# ← 加这行调试
            
            # 各边时间详细信息 没有速度的老版本
            #edge_details = []
            #for edge_id, times in seg_et.items():
                #t_start, t_end = times[0]
                #edge_details.append({
                    #'edge_id': edge_id,
                    #'t_start': t_start,
                    #'t_end': t_end,
                    #'duration': t_end - t_start,
                #})
                
            # 各边时间详细信息 加上速度的新版本    
            edge_details = []
            for edge_id, times in seg_et.items():
                t_start = times[0][0]
                t_end = times[0][1]
                v_start = times[0][2] if len(times[0]) > 2 else None
                v_end = times[0][3] if len(times[0]) > 3 else None
                
                # ← 新增：从 seg_edges 里找到这条边的实际起终点
                edge_from_node = None
                edge_to_node = None
                edge_length = None
                if seg_edges is not None:
                    for e in seg_edges:
                        if e[0] == edge_id:  # e = [edge_id, from, to, ..., length, ...]
                            edge_from_node = e[1]
                            edge_to_node = e[2]
                            edge_length = float(e[4])
                            break
                        
                # ← 新增：计算这条边的油耗（按时间比例分配 segment 总油耗）
                edge_fuel = None
                if seg_obj and len(seg_obj) > 1:
                        # 这条边占 segment 总时间的比例
                    time_ratio = (t_end - t_start) / seg_obj[0] if seg_obj[0] > 0 else 0
                    edge_fuel = seg_obj[1] * time_ratio  # 按比例分配燃油
                
                edge_details.append({
                    'edge_id': edge_id,
                    't_start': t_start,
                    't_end': t_end,
                    'duration': t_end - t_start,
                    'v_start': v_start,    # ← 加在这里
                    'v_end': v_end,       # ← 加在这里
                    'from_node': edge_from_node,  # ← 新增
                    'to_node': edge_to_node,      # ← 新增
                    'length': edge_length,         # ← 新增
                    'fuel': edge_fuel,             # ← 新增
                })
                
                
            segment_info = {
                'seg_idx': seg_idx,
                'from_node': from_node,
                'to_node': to_node,
                'seg_type': seg_type,
                'seg_length': seg_len,
                'seg_time': seg_obj[0],
                'seg_fuel': seg_obj[1],
                'solution_index': seg_sr,
                'edge_ids': edge_ids,
                'edge_details': edge_details,
            }
            aircraft_snapshot.append(segment_info)
            
                        # ← 加在这里
            print('sr raw:', seg_data.get('sr', 'NOT FOUND'))
            
            # 打印
            if v_start == 0:
                seg_type = type_map[0]
            print(f"\nSegment {seg_idx+1} [{seg_type}]:")
            print(f"  {from_node} → {to_node}")
            print(f"  长度: {seg_len:.1f}m, 时间: {seg_obj[0]:.2f}s, 燃油: {seg_obj[1]:.2f}kg")
            print(f"  选择方案: {seg_sr}")
            print(f"  各边时间:")
            for ed in edge_details:
                print(f"    {ed['edge_id']}: {ed['t_start']:.1f} → {ed['t_end']:.1f} ({ed['duration']:.2f}s), v: {ed['v_start']:.2f}→{ed['v_end']:.2f} m/s")
                
                 
                # 新新增 最后一步存到CSV
        import csv
        import os
        
        #csv_file = 'snapshot_all_aircrafts.csv'
        #csv_file = 'snapshot_all_aircrafts_1.3x.csv'
        #csv_file = 'snapshot_all_aircrafts_real.csv'
        #csv_file = 'snapshot_all_aircrafts_fixconflict.csv'
        csv_file = 'snapshot_all_aircrafts_roll.csv'
        file_exists = os.path.exists(csv_file)
        
        with open(csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    'aircraft_id', 'aircraft_type', 'start_node', 'end_node',
                    'total_time', 'total_fuel',
                    'seg_idx', 'seg_type', 'seg_from_node', 'seg_to_node',  # ← 改名区分
                    'seg_length', 'seg_time', 'seg_fuel', 'solution_index',
                    'edge_id', 
                    'edge_from_node', 'edge_to_node',  # ← 新增边的起终点
                    'edge_t_start', 'edge_t_end', 'edge_duration',
                    'edge_length', 'edge_avg_speed', 'edge_v_start', 'edge_v_end',  # ← 加在这里
                    'edge_fuel'  # ← 新增边的油耗
                ])
                file_exists = True
            
            for seg in aircraft_snapshot:
                for ed in seg['edge_details']:
                    edge_len = ed.get('length', None)  # ← 改成从 edge_details 里读
                    #edge_len = edge_length_dict.get(ed['edge_id'], None) # ← 加在这里
                    edge_avg_speed = edge_len / ed['duration'] if edge_len and ed['duration'] > 0 else None # ← 加在这里
                    writer.writerow([
                        aircraft[0], aircraft[1], startNode, endNode,
                        path[-1][2]['c'][0], path[-1][2]['c'][1],
                        seg['seg_idx'], seg['seg_type'], # ← 新增
                        seg['from_node'], seg['to_node'], # ← segment 的起终点
                        seg['seg_length'], seg['seg_time'], seg['seg_fuel'], seg['solution_index'],
                        ed['edge_id'],
                        ed['from_node'], ed['to_node'],  # ← 边的实际起终点
                        ed['t_start'], ed['t_end'], ed['duration'],
                        edge_len, edge_avg_speed, ed['v_start'], ed['v_end'],  # ← 加在这里
                        ed.get('fuel', None)  # ← 边的油耗
                    ])
                    
                    
        print(f"{'='*60}\n")
        # ===== 新增结束 =====
        
        
        
        conflicting_threshold=60 #distance in m, -1 to turn off
        pathEdges=[e  for segment in path for e in list(segment[2]['et'].keys())]
        print('pathEdges', pathEdges)
        for segment in path:
            edgeTimes=segment[2]['et']
            #print 'edgeTimes', edgeTimes
            for edgeId in edgeTimes:
                edgeTime=edgeTimes[edgeId][0]            
                #go through conflicting_edges and reserve edges that are nearer than threshold and not in path
                for edgeId2 in conflictingEdges[edgeId]:
                    if conflictingEdges[edgeId][edgeId2]<=conflicting_threshold and edgeId2 not in pathEdges:
                        #print 'reserving conflicting edge', edgeId2
                        if edgeId2 not in xedges:  ###新加的
                            print(f"Skipping edge {edgeId2} (not in reduced graph)")
                            continue
                        edge=xedges[edgeId2]
                        timeWindows=G[edge[1]][edge[2]]['tw']
                        G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        if edge[1] in G[edge[2]]:
                            G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        
                        
                edge=xedges[edgeId]
            
                

                timeWindows=G[edge[1]][edge[2]]['tw']
                #print 'edge', edgeId,
                #print 'timeWindows', timeWindows
                #print 'edgeTime', edgeTime,
                G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                if edge[1] in G[edge[2]]:
                    G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                #print 'newTimeWindows', G[edge[1]][edge[2]]['tw']
        #reserve rwyEdges for departures
        if aircraft[1] == 'departure' and rwyExits != {}:
            #print aircraft
            #figure out rwy
            for rwy in rwyExits:
                if int(aircraft[3]) in rwyExits[rwy]:
                    #reserve rwyEdges 60 s after reaching rwy
                    edgeTime=[int(aircraft[4][0])+int(selectedPath[-1][2]['c'][0]),int(aircraft[4][0])+int(selectedPath[-1][2]['c'][0])+60]
                    for edgeId in rwyEdges[rwy]:
                        edge=xedges[str(edgeId)]
                        timeWindows=G[edge[1]][edge[2]]['tw']
                        G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        #print edgeId, G[edge[1]][edge[2]]['tw']
                        if edge[1] in G[edge[2]]:
                            G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)                     
                    #print rwy
                    break
            else:
                print('no matching rwy for', aircraft)
                pass
                #raise KeyError('no matching rwy')         
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        runTimes.append(etime-stime)
    return selectedPaths,returnCosts,runTimes, numSols

def transit_scheduling(name,nodes,edges,aircrafts,dbases,heurDict,conflictingEdges,multiCosts=1,preference=[0,0,0],evenSelection=False,rwyEdges={},rwyExits={},costsOnly=False):
    """
    Namoa routing and scheduling algorithm for Transit. 
    
    """
    ##initialisation**************************************
    print('This is transit_scheduling for',name,'. multiCosts=',multiCosts,', preference=',preference, 'evenSelection=', evenSelection)
    stime=time.time()
    
    turns=[e for e in edges if e[5]=='turn']
    turns_flat = Set([turn[8] for turn in turns])
    edges2=[e for e in edges if e[5]!='runway']
    edgeSuccessors=buildEdgeSuccessors(edges2)
    segmentDict=writeSegments_transit(nodes,edges2,turns_flat,edgeSuccessors)
  
    xedges={}
    for edge in edges:
        xedges[edge[0]] = edge
    #construct NX graph
    G=nx.DiGraph()
    for edge in edges:
        if edge[5] != 'runway':
            #directed edge
            if '1' in edge[3]:
                #new turn edges from the gate are single direction (only for arrivals) as pushback is performed for departures
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                
            else:
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))

    #H = {'s':(3,3),'n1':(2,2),'n2':(2,2),'n3':(1,1),'n4':(1,1),'n5':(1,1),'n6':(0,0),'gama':(0,0)}
    #H = {'s':(0,0),'n1':(0,0),'n2':(0,0),'n3':(0,0),'n4':(0,0),'n5':(0,0),'n6':(0,0),'gama':(0,0)} 

    #reserve rwyEdges for arrivals
    #add new edges
    for edge in edges:
        if 'new' in edge[5]:
            for rwy in rwyExits:
                if int(edge[6]) in rwyEdges[rwy]:
                    rwyEdges[rwy].append(int(edge[0]))
    #print 'rwyEdges', rwyEdges
    for aircraft in aircrafts:
        if aircraft[1] == 'arrival':
            #print aircraft, rwyExits
            #figure out rwy
            for rwy in rwyExits:
                if int(aircraft[2]) in rwyExits[rwy]:
                    #reserve rwyEdges 60 s before arrival time
                    edgeTime=[int(aircraft[4][0])-60,int(aircraft[4][0])]
                    for edgeId in rwyEdges[rwy]:
                        edge=xedges[str(edgeId)]
                        timeWindows=G[edge[1]][edge[2]]['tw']
                        G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        #print G[edge[1]][edge[2]]['tw']
                        if edge[1] in G[edge[2]]:
                            G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)                     
                    #print rwy
                    break
            else:
                #print 'no matching rwy'
                raise KeyError('no matching rwy')
            #


    
    etime=time.time()
    print('initialisation time (s):', etime-stime)
    ##core algorithm**************************************
    runTimes=[]
    numSols=[]
    returnCosts=[]
    selectedPaths=[]
    for aircraft in aircrafts[:]:
        startNode=aircraft[2]
        endNode=aircraft[3]
        #H=heurDict[endNode]
        #print 'H',H,len(H)
        H={}
        for node in nodes:
            #length=nx.shortest_path_length(G,source=node,target=endNode,weight='length')
            
            H[node[0]]=(0,0,0)
            #H[node]=(calculateTurnFuel(length,'medium')[0],calculateTurnFuel(length,'medium')[1])
            #print 'len', H[node]
        print('Scheduling aircraft',aircraft[1], 'id', aircraft[0],'startNode', startNode, 'endNode',endNode)
        if aircraft[1]=='departure':
            
            for edge in edges:
                if edge[5]=='gate':
                    if startNode == edge[1]:
                        startNode = edge[2]
                        break
                    if startNode == edge[2]:
                        startNode = edge[1]
                        break
            print('Pushback to node', startNode)
        stime=time.time()
        
        #SG,Costs,Goaln = Namoa(G,H,'2448','1247',verbose=False)
        SG,Costs,Goaln = airportNamoa_transit(G,H,aircraft,nodes,edges, turns_flat,dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,preference,evenSelection,verbose=False)
        #cProfile.runctx('airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,verbose=False)',{'airportNamoa_kqpptw':airportNamoa_kqpptw,'G':G,'H':H,'aircraft':aircraft,'nodes':nodes,'edges':edges,'dbases':dbases,'edgeSuccessors':edgeSuccessors,'startNode':startNode,'endNode':endNode,'segmentDict':segmentDict,'multiCosts':multiCosts},{})

        #print 'Goaln', Goaln
        #plot_SG(nodes, edges,SG)
        if len(Costs)==0:
            print('No path found! Extending.')
            for extension in range(1,11):
                print('extending by', extension*60, 's')
                aircraft[4]=[int(aircraft[4][0])+extension*60]*3
                SG,Costs,Goaln = airportNamoa_transit(G,H,aircraft,nodes,edges, turns_flat,dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,preference,evenSelection,verbose=False)
        
                if len(Costs)>0:
                    break
            else:
                print('No path found! Quitting.')
                break
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        #print 'final SG', SG.edges(data=True)
        print('COSTS', len(Costs), Costs)
        #if costsOnly==True:
            #returnCosts.append(Costs)
        #import matplotlib.pyplot as plt
        #nx.draw_random(G)
        #plt.show()
        
        paths= BacktrackSeg(SG, G,startNode,endNode, Costs,verbose=False)
        numSols.append(len(Costs))
        #if len(paths)>3:
            #print 'xxx', aircraft[0]
        plot_paths=[]
        
        for i,path in enumerate(paths):
            print('path', path)
            #plot_paths.append([[seg[0],seg[1]] for seg in path])
            #plot_route(nodes,edges,[[seg[0],seg[1]] for seg in path],str(i))
            #for segment in path:
                #print 'objseg', segment[0], segment[1], segment[2]['obj']
        plot_routes(nodes,edges,plot_paths,'all')
        print('plot_paths', plot_paths)
        #reserve the one route, in this case the one with minimum obj
        calculatedCosts=[c[0]*preference[0]+c[1]*preference[1] for c in Costs]
        mincost=min(calculatedCosts)
        mincost_index=calculatedCosts.index(mincost)
        
        selectedPath=paths[mincost_index]        
        path=paths[mincost_index] 
        selectedPaths.append(path)
        returnCosts.append(selectedPath[-1][2]['c'])
        print('reserving path with cost', selectedPath[-1][2]['c'])
        conflicting_threshold=60 #distance in m, -1 to turn off
        pathEdges=[e  for segment in path for e in segment[2]['et'].keys()]
        print('pathEdges', pathEdges)
        print('selectedPath', selectedPath)
        for segment in path:
            edgeTimes=segment[2]['et']
            #print 'edgeTimes', edgeTimes
            for edgeId in edgeTimes:
                edgeTime=edgeTimes[edgeId][0]            
                #go through conflicting_edges and reserve edges that are nearer than threshold and not in path
                for edgeId2 in conflictingEdges[edgeId]:
                    if conflictingEdges[edgeId][edgeId2]<=conflicting_threshold and edgeId2 not in pathEdges:
                        #print 'reserving conflicting edge', edgeId2
                        edge=xedges[edgeId2]
                        timeWindows=G[edge[1]][edge[2]]['tw']
                        G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        if edge[1] in G[edge[2]]:
                            G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        
                        
                edge=xedges[edgeId]
            
                

                timeWindows=G[edge[1]][edge[2]]['tw']
                #print 'edge', edgeId,
                #print 'timeWindows', timeWindows
                #print 'edgeTime', edgeTime,
                G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                if edge[1] in G[edge[2]]:
                    G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                #print 'newTimeWindows', G[edge[1]][edge[2]]['tw']
        #reserve rwyEdges for departures
        if aircraft[1] == 'departure':
            #print aircraft
            #figure out rwy
            for rwy in rwyExits:
                if int(aircraft[3]) in rwyExits[rwy]:
                    #reserve rwyEdges 60 s after reaching rwy
                    edgeTime=[int(aircraft[4][0])+int(selectedPath[-1][2]['c'][0]),int(aircraft[4][0])+int(selectedPath[-1][2]['c'][0])+60]
                    for edgeId in rwyEdges[rwy]:
                        edge=xedges[str(edgeId)]
                        timeWindows=G[edge[1]][edge[2]]['tw']
                        G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        #print edgeId, G[edge[1]][edge[2]]['tw']
                        if edge[1] in G[edge[2]]:
                            G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)                     
                    #print rwy
                    break
            else:
                print('no matching rwy for', aircraft)
                pass
                #raise KeyError('no matching rwy')
        
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        runTimes.append(etime-stime)
    return selectedPaths,returnCosts,runTimes, numSols

def sim_scheduling(name,nodes,edges,aircrafts,dbases,heurDict,conflictingEdges,multiCosts=1,preference=[0,0,0],evenSelection=False,costsOnly=False,path_edges=[],route_to_follow=[]):
    """
    Namoa routing and scheduling algorithm for comparison with k-QPPTW. 
    Implements turn segment creation (>30 deg) according to k-QPPTW in landmarks.py and mo_astar.py
    """
    ##initialisation**************************************
    holding_enabled=False
    print('This is sim_scheduling for',name,'. multiCosts=',multiCosts,', preference=',preference, 'evenSelection=', evenSelection, 'holding_enabled=', holding_enabled)
    stime=time.time()
    
    

    edges2=[e for e in edges if e[5]!='runway']
    edgeSuccessors=buildEdgeSuccessors(edges2)
    segmentDict=writeSegments_sim(nodes,edges2,[],edgeSuccessors)
  
    xedges={}
    for edge in edges:
        xedges[edge[0]] = edge
    #construct NX graph
    G=nx.DiGraph()
    for edge in edges:
        if edge[5] != 'runway':
            #block tws outside of route_to_follow
            if len(route_to_follow)>0 and edge[0] not in route_to_follow:
                
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,1.0]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,1.0]],length=float(edge[4]))
            else:
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))

    #H = {'s':(3,3),'n1':(2,2),'n2':(2,2),'n3':(1,1),'n4':(1,1),'n5':(1,1),'n6':(0,0),'gama':(0,0)}
    #H = {'s':(0,0),'n1':(0,0),'n2':(0,0),'n3':(0,0),'n4':(0,0),'n5':(0,0),'n6':(0,0),'gama':(0,0)} 

    
    etime=time.time()
    print('initialisation time (s):', etime-stime)
    ##core algorithm**************************************
    runTimes=[]
    numSols=[]
    returnCosts=[]
    selectedPaths=[]
    for aircraft in aircrafts[:]:
        startNode=aircraft[2]
        endNode=aircraft[3]
        H=heurDict[endNode]
        if aircraft[0] in path_edges:
            pathEdges=path_edges[aircraft[0]]
        else:
            pathEdges=[]
        #if aircraft[0] !='435':
            #multiCosts=1
        #else:
            #multiCosts=3
        print('aircraft', aircraft, multiCosts)
        #print 'pathEdgesx', pathEdges
        #print 'H',H,len(H)
        #H={}
        #for node in nodes:
            ##length=nx.shortest_path_length(G,source=node,target=endNode,weight='length')
            
            #H[node[0]]=(0,0)
            #H[node]=(calculateTurnFuel(length,'medium')[0],calculateTurnFuel(length,'medium')[1])
            #print 'len', H[node]
        print('Scheduling aircraft',aircraft[1], 'id', aircraft[0],'startNode', startNode, 'endNode',endNode)
        stime=time.time()
        
        #SG,Costs,Goaln = Namoa(G,H,'2448','1247',verbose=False)
        SG,Costs,Goaln = airportNamoa_sim(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,preference,evenSelection,pathEdges=pathEdges,holding_enabled=False,verbose=False)
        #cProfile.runctx('airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,verbose=False)',{'airportNamoa_kqpptw':airportNamoa_kqpptw,'G':G,'H':H,'aircraft':aircraft,'nodes':nodes,'edges':edges,'dbases':dbases,'edgeSuccessors':edgeSuccessors,'startNode':startNode,'endNode':endNode,'segmentDict':segmentDict,'multiCosts':multiCosts},{})

        #print 'Goaln', Goaln
        #plot_SG(nodes, edges,SG)
        if len(Costs)==0:
            print('No path found! Extending.')
            for extension in range(1,11):
                print('extending by', extension*60, 's')
                aircraft[4]=[int(aircraft[4][0])+extension*60]*3
                SG,Costs,Goaln = airportNamoa_sim(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,preference,evenSelection,holding_enabled=False,verbose=False)
                if len(Costs)>0:
                    break
            else:
                print('No path found! Quitting.')
                break
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        #print 'final SG', SG.edges(data=True)
        print('COSTS', len(Costs), Costs            )
        #if costsOnly==True:
            #returnCosts.append(Costs)
        #import matplotlib.pyplot as plt
        #nx.draw_random(G)
        #plt.show()
        
        paths= BacktrackSeg(SG, G,startNode,endNode, Costs,verbose=False)
        numSols.append(len(Costs))
        #if len(paths)>3:
            #print 'xxx', aircraft[0]
        plot_paths=[]
        
        for i,path in enumerate(paths):
            print('path', path)
            #plot_paths.append([[seg[0],seg[1]] for seg in path])
            #plot_route(nodes,edges,[[seg[0],seg[1]] for seg in path],str(i))
            #for segment in path:
                #print 'objseg', segment[0], segment[1], segment[2]['obj']
        #plot_routes(nodes,edges,plot_paths,'all')
        print('plot_paths', plot_paths)
        #reserve the one route, in this case the one with minimum obj
        calculatedCosts=[c[0]*preference[0]+c[1]*preference[1] for c in Costs]
        mincost=min(calculatedCosts)
        mincost_index=calculatedCosts.index(mincost)
        
        selectedPath=paths[mincost_index]        
        path=paths[mincost_index] 
        selectedPaths.append(path)
        returnCosts.append(selectedPath[-1][2]['c'])
        print('reserving path with cost', selectedPath[-1][2]['c'])
        conflicting_threshold=60 #distance in m, -1 to turn off
        pathEdges=[e  for segment in path for e in segment[2]['et'].keys()]
        pathEdges2={}
        for seg in selectedPath:
            
            for e in seg[2]['et']:
                pathEdges2[e]=seg[2]['et'][e][0]
        pathEdges.sort(key= lambda x: pathEdges2[x][0])        
        print('pathEdges', pathEdges)
        for segment in path:
            edgeTimes=segment[2]['et']
            #print 'edgeTimes', edgeTimes
            for edgeId in edgeTimes:
                edgeTime=edgeTimes[edgeId][0]            
                #go through conflicting_edges and reserve edges that are nearer than threshold and not in path
                for edgeId2 in conflictingEdges[edgeId]:
                    if conflictingEdges[edgeId][edgeId2]<=conflicting_threshold and edgeId2 not in pathEdges:
                        #print 'reserving conflicting edge', edgeId2
                        edge=xedges[edgeId2]
                        timeWindows=G[edge[1]][edge[2]]['tw']
                        G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        if edge[1] in G[edge[2]]:
                            G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                        
                        
                edge=xedges[edgeId]
            
                

                timeWindows=G[edge[1]][edge[2]]['tw']
                #print 'edge', edgeId,
                #print 'timeWindows', timeWindows
                #print 'edgeTime', edgeTime,
                G[edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                if edge[1] in G[edge[2]]:
                    G[edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                #print 'newTimeWindows', G[edge[1]][edge[2]]['tw']
        
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        runTimes.append(etime-stime)
    return selectedPaths,returnCosts,runTimes, numSols

def sim_ccp_scheduling(name,nodes,edges,aircrafts,dbases,heurDict,conflictingEdges,multiCosts=1,preference=[0,0,0],evenSelection=False,costsOnly=False,path_edges=[],route_to_follow=[]):
    """
    Constraint chance programming routing and scheduling algorithm for simulation. 
    Implements turn segment creation (>30 deg) (both edges are turn) in landmarks.py and mo_astar.py
    """
    ##initialisation**************************************
    scenarios=20
    conflevel = 0.5
    rwy_holding_edges = ['2', '5', '10', '14', '77', '81', '87', '99', '103', '107', '151', '158', '162', '229', '234', '248', '261', '265']#cgk
    print('This is sim_ccp_scheduling for',name,'. multiCosts=',multiCosts,', preference=',preference, 'evenSelection=', evenSelection)
    stime=time.time()
    
    
    

    edges2=[e for e in edges if e[5]!='runway']
    edgeSuccessors=buildEdgeSuccessors(edges2)
    segmentDict=writeSegments_sim(nodes,edges2,[],edgeSuccessors)
  
    xedges={}
    for edge in edges:
        xedges[edge[0]] = edge
    
    #separate TWs for each scenario 
    Gs=[]
    speeds={x:{} for x in range(scenarios)}
    random.seed(6353)
    for scenario_index in range(scenarios+1):
        #construct NX graph
        G=nx.DiGraph()
        for edge in edges:
            if edge[5] != 'runway':
                #block tws outside of route_to_follow
                if len(route_to_follow)>0 and edge[0] not in route_to_follow:
                    
                    G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,1.0]],length=float(edge[4]))
                    G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,1.0]],length=float(edge[4]))
                else:
                    G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                    G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
        Gs.append(G)

    for scenario_index in range(scenarios):   
        for aircraft in aircrafts:
            average_speed_straight=0
            while average_speed_straight<4 or average_speed_straight >15:
                average_speed_straight = random.gauss(7.0,4.0)
            speeds[scenario_index][aircraft[0]]=average_speed_straight
        

    
    etime=time.time()
    print('initialisation time (s):', etime-stime)
    ##core algorithm**************************************
    runTimes=[]
    numSols=[]
    returnCosts=[]
    selectedPaths=[]
    for aircraft in aircrafts[:]:
        startNode=aircraft[2]
        endNode=aircraft[3]
        H=heurDict[endNode]
        if aircraft[0] in path_edges:
            pathEdges=path_edges[aircraft[0]]
        else:
            pathEdges=[]
        #if aircraft[0] !='435':
            #multiCosts=1
        #else:
            #multiCosts=3
        print('aircraft', aircraft, multiCosts)
        #print 'pathEdgesx', pathEdges
        #print 'H',H,len(H)
        #H={}
        #for node in nodes:
            ##length=nx.shortest_path_length(G,source=node,target=endNode,weight='length')
            
            #H[node[0]]=(0,0)
            #H[node]=(calculateTurnFuel(length,'medium')[0],calculateTurnFuel(length,'medium')[1])
            #print 'len', H[node]
        
        print('Scheduling aircraft',aircraft[1], 'id', aircraft[0],'startNode', startNode, 'endNode',endNode, 'average_speed_straight', [speeds[x][aircraft[0]] for x in range(scenarios) ])
        ccp_routes=[]
        ccp_nodes=[]
        
        stime=time.time()
        
        for scenario_index in range(scenarios):
            print('scenario_index', scenario_index, speeds[scenario_index][aircraft[0]])
            #set constant speed 
            dbase_constant = {x:speeds[scenario_index][aircraft[0]] for x in range(0,5000)}
            dbases={'medium':{'straight':dbase_constant,'breakaway':dbase_constant,'hold':dbase_constant}}
            dbases['heavy']={'straight':dbase_constant,'breakaway':dbase_constant,'hold':dbase_constant} 
            
            SG,Costs,Goaln = airportNamoa_sim2(Gs[scenario_index],H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,preference,evenSelection,pathEdges=pathEdges,verbose=False)
            #cProfile.runctx('airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,verbose=False)',{'airportNamoa_kqpptw':airportNamoa_kqpptw,'G':G,'H':H,'aircraft':aircraft,'nodes':nodes,'edges':edges,'dbases':dbases,'edgeSuccessors':edgeSuccessors,'startNode':startNode,'endNode':endNode,'segmentDict':segmentDict,'multiCosts':multiCosts},{})

            #print 'Goaln', Goaln
            #plot_SG(nodes, edges,SG)
            if len(Costs)==0:
                print('No path found! Extending.')
                for extension in range(1,11):
                    print('extending by', extension*60, 's')
                    aircraft[4]=[int(aircraft[4][0])+extension*60]*3
                    SG,Costs,Goaln = airportNamoa_sim2(Gs[scenario_index],H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,preference,evenSelection,verbose=False)
                    if len(Costs)>0:
                        break
                else:
                    print('No path found! Quitting.')
                    break

            #print 'final SG', SG.edges(data=True)
            print('COSTS', len(Costs), Costs)
            #if costsOnly==True:
                #returnCosts.append(Costs)
            #import matplotlib.pyplot as plt
            #nx.draw_random(G)
            #plt.show()
            
            paths= BacktrackSeg(SG, Gs[scenario_index],startNode,endNode, Costs,verbose=False)
            numSols.append(len(Costs))
            #if len(paths)>3:
                #print 'xxx', aircraft[0]
            plot_paths=[]
            
            #for i,path in enumerate(paths):
                #print('path', path)
                #plot_paths.append([[seg[0],seg[1]] for seg in path])
                #plot_route(nodes,edges,[[seg[0],seg[1]] for seg in path],str(i))
                #for segment in path:
                    #print 'objseg', segment[0], segment[1], segment[2]['obj']
            #plot_routes(nodes,edges,plot_paths,'all')
            #print('plot_paths', plot_paths)
            #reserve the one route, in this case the one with minimum obj
            calculatedCosts=[c[0]*preference[0]+c[1]*preference[1] for c in Costs]
            mincost=min(calculatedCosts)
            mincost_index=calculatedCosts.index(mincost)
            
            selectedPath=paths[mincost_index]        
            path=paths[mincost_index] 
            selectedPaths.append(path)
            returnCosts.append(selectedPath[-1][2]['c'])
            if [x[:2] for x in path] in ccp_nodes:
                continue
            
            ccp_routes.append(path)
            ccp_nodes.append([x[:2] for x in path])
        #select best ccp route
        print('ccp_routes', len(ccp_routes))
        route_best_taxitime_confi = float('inf')
        selected_routes=None
        selected_route=None
        for ccp_route in ccp_routes:
            taxitimes, new_route, new_routes = EvaluateRouteConfiProfit(ccp_route,aircraft,scenarios,conflevel,[speeds[x][aircraft[0]] for x in range(scenarios) ],nodes,edges,Gs,multiCosts,preference,evenSelection,rwy_holding_edges,pathEdges,verbose=False)
            print('taxitimes', taxitimes)
            #print('new_routes', new_routes)
            if taxitimes[0] < route_best_taxitime_confi:

                route_best_taxitime_confi = taxitimes[0]
                selected_routes = new_routes
                selected_route = new_route
        
        
        print('reserving path with ccp cost', route_best_taxitime_confi)
        print('selected_route', selected_route)
        conflicting_threshold=60 #distance in m, -1 to turn off
        pathEdges=[e  for segment in selected_routes[0] for e in segment[2]['et'].keys()]
        pathEdges2={}
        for seg in selected_routes[0]:
            
            for e in seg[2]['et']:
                pathEdges2[e]=seg[2]['et'][e][0]
        pathEdges.sort(key= lambda x: pathEdges2[x][0])        
        print('pathEdges', pathEdges)
        for scenario_index in range(scenarios):
            for segment in selected_routes[scenario_index]:
                edgeTimes=segment[2]['et']
                #print 'edgeTimes', edgeTimes
                for edgeId in edgeTimes:
                    edgeTime=edgeTimes[edgeId][0]            
                    #go through conflicting_edges and reserve edges that are nearer than threshold and not in path
                    for edgeId2 in conflictingEdges[edgeId]:
                        if conflictingEdges[edgeId][edgeId2]<=conflicting_threshold and edgeId2 not in pathEdges:
                            #print 'reserving conflicting edge', edgeId2
                            edge=xedges[edgeId2]
                            timeWindows=Gs[scenario_index][edge[1]][edge[2]]['tw']
                            Gs[scenario_index][edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                            if edge[1] in Gs[scenario_index][edge[2]]:
                                Gs[scenario_index][edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                            
                            
                    edge=xedges[edgeId]
                
                    

                    timeWindows=Gs[scenario_index][edge[1]][edge[2]]['tw']
                    #print 'edge', edgeId,
                    #print 'timeWindows', timeWindows
                    #print 'edgeTime', edgeTime,
                    Gs[scenario_index][edge[1]][edge[2]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                    if edge[1] in Gs[scenario_index][edge[2]]:
                        Gs[scenario_index][edge[2]][edge[1]]['tw']=adjustTimeWindows(timeWindows,edgeTime)
                    #print 'newTimeWindows', G[edge[1]][edge[2]]['tw']
        
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        runTimes.append(etime-stime)
    return selectedPaths,returnCosts,runTimes, numSols

def main(name,nodes,edges,aircrafts,multiCosts,dbases,heurDict,conflictingEdges,preference,evenSelection,rwyEdges,rwyExits,path_edges=[],route_to_follow=[]):
    #FCFS ordering of aircraft
    aircrafts.sort(key=lambda x:int(x[4][0]))
    c=1
    if 'transit' in name:
        _,returnCosts,runTimes,numSols=transit_scheduling(name,nodes,edges,aircrafts,dbases,heurDict,conflictingEdges,multiCosts,preference,evenSelection,rwyEdges,rwyExits)
    elif '_sim_ccp' in name:
        selectedPaths,returnCosts,runTimes,numSols=sim_ccp_scheduling(name,nodes,edges,aircrafts,dbases,heurDict,conflictingEdges,multiCosts,preference,evenSelection,False,path_edges,route_to_follow)        
        
    elif '_sim' in name:
        selectedPaths,returnCosts,runTimes,numSols=sim_scheduling(name,nodes,edges,aircrafts,dbases,heurDict,conflictingEdges,multiCosts,preference,evenSelection,False,path_edges,route_to_follow)
    else:
        selectedPaths,returnCosts,runTimes,numSols=kqpptw_comp_scheduling(name,nodes,edges,aircrafts,dbases,heurDict,conflictingEdges,multiCosts,preference,evenSelection,False,path_edges,route_to_follow,prebuilt_G=None,locked_time_windows=None)  # ← 新增参数：锁定的时间窗口字典  # ← 添加这个参数

    print('processed', len(runTimes), 'aircraft')
    print('runTimes min, max, avg',min(runTimes), max(runTimes), sum(runTimes)/len(runTimes)) 
    print('numSols max, avg', max(numSols), sum(numSols)/float(len(numSols))) 
    print('totalCosts', sum([float(c[0]) for c in returnCosts]), sum([float(c[1]) for c in returnCosts]))
    return selectedPaths,returnCosts,runTimes,numSols

if __name__ == "__main__":
    airportInstance='hkg'
    rwyEdgesDict={}
    rwyExitsDict={}
    # if len(sys.argv) > 1:
    #     airportInstance = str(sys.argv[1])
    multiCosts=1
    preference = [1000000000, 0, 0]#偏好要改
    evenSelection = False
    # preference =
    # if len(sys.argv) > 2:
    #     multiCosts = int(str(sys.argv[2]))
    #     preference = [float(w) for w in sys.argv[3][1:-1].split(',')]
    #     evenSelection = int(str(sys.argv[4])) == 1
    if airportInstance=="doh":
        
        _, nodes, edges = gm_parser('data/doh.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('data/doh_all.acr','')#('./doh_ins1.txt','')#
        dbases={'medium':{'straight':readDbase('data/dbase_doh_medium.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('data/dbase_doh_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_doh_heavy.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('data/dbase_doh_hold_heavy.txt')} 
        heurDict=readDict('data/heur_doh.csv')  
        name='doh'
        path_edges=[]
        conflictingEdges=readConflictingEdges('data/doh_conflicting_edges.txt')
    elif airportInstance=="doh0":
        
        _, nodes, edges = gm_parser('data/doh.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('./doh0.txt','')#('hkg_17_jan_2017_11.acr','')
        dbases={'medium':{'straight':readDbase('data/dbase_doh_medium.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('data/dbase_doh_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_doh_heavy.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('data/dbase_doh_hold_heavy.txt')} 
        heurDict=readDict('data/heur_doh.csv')  
        name='doh0'
        path_edges=[]
        conflictingEdges=readConflictingEdges('data/doh_conflicting_edges.txt')
    elif airportInstance=="doh25":
        
        _, nodes, edges = gm_parser('data/doh.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('./doh25.txt','')#('hkg_17_jan_2017_11.acr','')
        dbases={'medium':{'straight':readDbase('data/dbase_doh_medium.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('data/dbase_doh_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_doh_heavy.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('data/dbase_doh_hold_heavy.txt')} 
        heurDict=readDict('data/heur_doh.csv')  
        name='doh25'
        path_edges=[]
        conflictingEdges=readConflictingEdges('data/doh_conflicting_edges.txt') 
    elif airportInstance=="doh50":
        
        _, nodes, edges = gm_parser('data/doh.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('./doh50.txt','')#('hkg_17_jan_2017_11.acr','')
        dbases={'medium':{'straight':readDbase('data/dbase_doh_medium.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('data/dbase_doh_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_doh_heavy.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('data/dbase_doh_hold_heavy.txt')} 
        heurDict=readDict('data/heur_doh.csv')  
        name='doh50'
        path_edges=[]
        conflictingEdges=readConflictingEdges('data/doh_conflicting_edges.txt') 
    elif airportInstance=="doh75":
        
        _, nodes, edges = gm_parser('data/doh.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('./doh75.txt','')#('hkg_17_jan_2017_11.acr','')
        dbases={'medium':{'straight':readDbase('data/dbase_doh_medium.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('data/dbase_doh_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_doh_heavy.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('data/dbase_doh_hold_heavy.txt')} 
        heurDict=readDict('data/heur_doh.csv')  
        name='doh75'
        path_edges=[]
        conflictingEdges=readConflictingEdges('data/doh_conflicting_edges.txt')
    elif airportInstance=="doh100":
        
        _, nodes, edges = gm_parser('data/doh.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('./doh100.txt','')#('hkg_17_jan_2017_11.acr','')
        dbases={'medium':{'straight':readDbase('data/dbase_doh_medium.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('data/dbase_doh_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_doh_heavy.txt'),'breakaway':readDbase('data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('data/dbase_doh_hold_heavy.txt')} 
        heurDict=readDict('data/heur_doh.csv')  
        name='doh100'
        path_edges=[]
        conflictingEdges=readConflictingEdges('data/doh_conflicting_edges.txt')         
    elif airportInstance=="hkg":
        _, nodes, edges = gm_parser('hkg_network_post.txt','data/PEK5_angles.txt') #data/hkg_network_post.txt
        _, _, _, aircrafts = gm_parser2('test_10_aircraft_testset_3000-3010.acr','')#('hkg_ins1.txt','')#
                        # 添加这行限制飞机数量：
        #aircrafts = aircrafts[:10]  # ← 只测试前10架飞机
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg2_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')} 
        heurDict=readDict('data/heur_hkg.csv')
        name='hkg'
        conflictingEdges=readConflictingEdges('data/hkg_conflicting_edges_post.txt')
        path_edges=[]#read_path_edges('hkg_n1_p0469_071_0_no_conf.txt')
    elif airportInstance=="hkg_ins2":
        _, nodes, edges = gm_parser('data/hkg_network_post.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('hkg_ins2.txt','')#('data/hkg_17_jan_2017.acr','')#
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg2_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')} 
        heurDict=readDict('data/heur_hkg.csv')
        name='hkg'
        conflictingEdges=readConflictingEdges('data/hkg_conflicting_edges_post.txt')
        path_edges=[]#read_path_edges('hkg_n1_p0469_071_0_no_conf.txt')        
    elif airportInstance=="hkg0":
        _, nodes, edges = gm_parser('data/hkg_network_post.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('hkg0.txt','')#('data/hkg_17_jan_2017.acr','')#
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg2_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')} 
        heurDict=readDict('data/heur_hkg.csv')
        name='hkg0'
        conflictingEdges=readConflictingEdges('data/hkg_conflicting_edges_post.txt')
        path_edges=read_path_edges('hkg_n1_p0469_071_0_no_conf.txt')
    elif airportInstance=="hkg25":
        _, nodes, edges = gm_parser('data/hkg_network_post.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('hkg25.txt','')#('data/hkg_17_jan_2017.acr','')#
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg2_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')} 
        heurDict=readDict('data/heur_hkg.csv')
        name='hkg25'
        conflictingEdges=readConflictingEdges('data/hkg_conflicting_edges_post.txt')
        path_edges=[]#read_path_edges('hkg_n1_p0469_071_0_no_conf.txt')
    elif airportInstance=="hkg50":
        _, nodes, edges = gm_parser('data/hkg_network_post.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('hkg50.txt','')#('data/hkg_17_jan_2017.acr','')#
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg2_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')} 
        heurDict=readDict('data/heur_hkg.csv')
        name='hkg50'
        conflictingEdges=readConflictingEdges('data/hkg_conflicting_edges_post.txt')
        path_edges=[]#read_path_edges('hkg_n1_p0469_071_0_no_conf.txt')
    elif airportInstance=="hkg75":
        _, nodes, edges = gm_parser('data/hkg_network_post.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('hkg75.txt','')#('data/hkg_17_jan_2017.acr','')#
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg2_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')} 
        heurDict=readDict('data/heur_hkg.csv')
        name='hkg75'
        conflictingEdges=readConflictingEdges('data/hkg_conflicting_edges_post.txt')
        path_edges=[]#read_path_edges('hkg_n1_p0469_071_0_no_conf.txt')
    elif airportInstance=="hkg100":
        _, nodes, edges = gm_parser('data/hkg_network_post.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('hkg100.txt','')#('data/hkg_17_jan_2017.acr','')#
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg2_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')} 
        heurDict=readDict('data/heur_hkg.csv')
        name='hkg100'
        conflictingEdges=readConflictingEdges('data/hkg_conflicting_edges_post.txt')
        path_edges=[]#read_path_edges('hkg_n1_p0469_071_0_no_conf.txt')        
    elif airportInstance=="pek":
        _, nodes, edges = gm_parser('data/pek5.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('data/pek_all.acr','') #('pek_ins2.txt','')  #
        heurDict=readDict('data/heur_pek.csv')
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')} 
        conflictingEdges=readConflictingEdges('data/pek5_conflicting_edges.txt')
        name='pek'
        path_edges=[]
        #if range1!=None:
            #aircrafts[:]=aircrafts[range1:range2]
            #aircrafts.sort(key=lambda x:int(x[4][0]))
            #name='pek_'+str(range1)+'x'+str(range2)+'_'
        #heurDict=readDict('data/heur_pek.csv')  
    elif airportInstance=="pek_ins2":
        _, nodes, edges = gm_parser('data/pek5.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('pek_ins2.txt','')  #('data/pek_all.acr','')#
        heurDict=readDict('data/heur_pek.csv')
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')} 
        conflictingEdges=readConflictingEdges('data/pek5_conflicting_edges.txt')
        name='pek'
        path_edges=[]        
    elif airportInstance=="pek0":
        _, nodes, edges = gm_parser('data/pek5.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('pek0.txt','')  #('data/pek_all.acr','')#
        heurDict=readDict('data/heur_pek.csv')
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')} 
        conflictingEdges=readConflictingEdges('data/pek5_conflicting_edges.txt')
        name='pek0'
        path_edges=[]
    elif airportInstance=="pek25":
        _, nodes, edges = gm_parser('data/pek5.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('pek25.txt','')  #('data/pek_all.acr','')#
        heurDict=readDict('data/heur_pek.csv')
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')} 
        conflictingEdges=readConflictingEdges('data/pek5_conflicting_edges.txt')
        name='pek25'
        path_edges=[]
    elif airportInstance=="pek50":
        _, nodes, edges = gm_parser('data/pek5.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('pek50.txt','')  #('data/pek_all.acr','')#
        heurDict=readDict('data/heur_pek.csv')
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')} 
        conflictingEdges=readConflictingEdges('data/pek5_conflicting_edges.txt')
        name='pek50'
        path_edges=[]
    elif airportInstance=="pek75":
        _, nodes, edges = gm_parser('data/pek5.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('pek75.txt','')  #('data/pek_all.acr','')#
        heurDict=readDict('data/heur_pek.csv')
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')} 
        conflictingEdges=readConflictingEdges('data/pek5_conflicting_edges.txt')
        name='pek75'
        path_edges=[]
    elif airportInstance=="pek100":
        _, nodes, edges = gm_parser('data/pek5.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('pek100.txt','')  #('data/pek_all.acr','')#
        heurDict=readDict('data/heur_pek.csv')
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')} 
        conflictingEdges=readConflictingEdges('data/pek5_conflicting_edges.txt')
        name='pek100'
        path_edges=[]        
    elif airportInstance=="man":
        _, nodes, edges,_ = gm_parser2('data/man_gm.txt','data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('..results/data/man_1_9_2011_6.acr','')#('hkg_17_jan_2017_11.acr','')  
        heurDict=readDict('data/heur_man_sb2.csv')
        dbases={'medium':{'straight':readDbase('data/dbase_man_sb2_medium.txt'),'breakaway':readDbase('data/dbase_man_sb2_breakaway_medium.txt'),'hold':readDbase('data/dbase_man_sb2_hold2_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_man_sb2_heavy.txt'),'breakaway':readDbase('data/dbase_man_sb2_breakaway_heavy.txt'),'hold':readDbase('data/dbase_man_sb2_hold2_heavy.txt')} 
        conflictingEdges=readConflictingEdges('data/man_sb2_conflicting_edges.txt')
        name='man'  
        rwyEdgesDict={'23R/05L':[325,557,565,566,573,574,578,66,579,584],'23L/05R':[]}
        rwyExitsDict={'23R/05L':(146,130),'23L/05R':[112]}         
    elif airportInstance=="transitMan":
        from landmarks_transit import turnParser_transit
        from databaseTransit import readDbaseTransit
        from databaseTransit import readTurnsTransit
        from mo_astar import airportNamoa_transit
        from landmarks_transit import writeSegments_transit
        nodes1, edges1 = gm_parser1('data/man2.txt')
        _, _, _, aircrafts = gm_parser2('data/man_1_9_2011_6_.acr','')#('data/man_1_9_2011_6_.acr','')
        #heurDict=readDict('data/heur_pek.csv')
        heurDict={}
        dbases={'medium':{'straight':readDbaseTransit('data/segmentsRepaired8.dat', 'data/segmentsOut7.txt'),'turn':readTurnsTransit('data/turnsDbase3.txt')}}
        dbases['heavy']={'straight':readDbaseTransit('data/segmentsRepaired8.dat', 'data/segmentsOut7.txt'),'turn':readTurnsTransit('data/turnsDbase3.txt')}
        conflictingEdges=readConflictingEdges('data/man_conflicting_edges6.txt')
        name='transitMan' 
        turnNodes, newEdges, turns=turnParser_transit('data/turns7.txt')
        edges = edges1+newEdges+turns
        nodes=nodes1+turnNodes
        rwyEdgesDict={'23R/05L':[76,75,74,517,348,349,518,350,513,341,512,514,343,339,338,337,237,236,235,234,233,232,335,334,333,332,331,330,208,209,210,211,212,298,299,300,301,527,533,160,161,162,163,164,325,326,327,545,5,4,3,2,1],'23L/05R':[217,218,219,220,221,308,539,222,223,224,225,314,542,226,227,228,543,318,319,320,321,322,323,197,198,199,200,201,202]}
        rwyExitsDict={'23R/05L':(166,441,440,434,433,426,419,417,418,90),'23L/05R':(318,413,292)}
    elif airportInstance=="cgk_sim":
        _, nodes, edges = gm_parser('data/cgk.txt','data/PEK5_angles.txt')
        _, _, _, aircraftsx = gm_parser2('data/cgk_sim_201907.acr','')#('data/hkg_test.acr','')#
        xnodes={n[0]:n for n in nodes}
        aircrafts=[]
        for a in aircraftsx:
            if not any(c.isalpha() for c in a[0].split('_')[0]):
                continue
            #skip aircraft not starting/finishing at rwy/gate
            if a[1].lower()=='arrival' and xnodes[a[2]][6]!='rwy':
                continue
            if a[1].lower()=='departure' and xnodes[a[3]][6]!='rwy':
                continue            
            aircrafts.append(a)
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')}
        heurDict=readDict('./heur_cgk.csv')
        name='cgk_sim'
        conflictingEdges=readConflictingEdges('cgk_conflicting_edges.txt') 
        path_edges=[]
        for aircraft in aircrafts:
            if len(aircraft)<13:
                aircraft.extend([0,0,0,0,0,0,0,0,0,0])
        if aircraft[10]=='M':
            aircraft[12]=2
        elif aircraft[10]=='H':
            aircraft[12]=3
    elif airportInstance=="cgk_sim_ccp":
        _, nodes, edges = gm_parser('data/cgk_.txt','data/PEK5_angles.txt')
        _, _, _, aircraftsx = gm_parser2('data/cgk_rnd30.acr','')#('data/hkg_test.acr','')#
        xnodes={n[0]:n for n in nodes}
        aircrafts=[]
        for a in aircraftsx:
            #if not any(c.isalpha() for c in a[0].split('_')[0]):
                #continue
            #skip aircraft not starting/finishing at rwy/gate
            if a[1].lower()=='arrival' and xnodes[a[2]][6]!='rwy':
                continue
            if a[1].lower()=='departure' and xnodes[a[3]][6]!='rwy':
                continue            
            aircrafts.append(a)
        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')} 
        heurDict=readDict('data/heur_cgk_.csv')
        name='cgk_sim_ccp'
        conflictingEdges=readConflictingEdges('data/cgk_conflicting_edges_.txt') 
        path_edges=[]
        for aircraft in aircrafts:
            if len(aircraft)<13:
                aircraft.extend([0,0,0,0,0,0,0,0,0,0])
            if aircraft[10]=='M':
                aircraft[12]=2
            elif aircraft[10]=='H':
                aircraft[12]=3                     
    elif airportInstance=="stn_sim":
        _, nodes, edges = gm_parser('data/stn_.txt','data/PEK5_angles.txt')
        _, _, _, aircraftsx = gm_parser2('data/stn_sim_efps.acr','')#('data/hkg_test.acr','')#
        xnodes={n[0]:n for n in nodes}
        aircrafts=[]
        for a in aircraftsx:
            #if not any(c.isalpha() for c in a[0].split('_')[0]):
                #continue
            #skip aircraft not starting/finishing at rwy/gate
            if a[1].lower()=='arrival' and xnodes[a[2]][6]!='rwy':
                continue
            if a[1].lower()=='departure' and xnodes[a[3]][6]!='rwy':
                continue
            aircrafts.append(a)
        #dbase_constant = {x:7.0 for x in range(0,5000)}
        #dbases={'medium':{'straight':dbase_constant,'breakaway':dbase_constant,'hold':dbase_constant}}
        #dbases['heavy']={'straight':dbase_constant,'breakaway':dbase_constant,'hold':dbase_constant}

        dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('data/dbase_pek_hold_heavy.txt')}
        heurDict=readDict('./heur_stn_.csv')
        name='stn_sim'
        conflictingEdges=readConflictingEdges('stn_conflicting_edges_.txt')
        path_edges=[]
        for aircraft in aircrafts:
            if len(aircraft)<13:
                aircraft.extend([0,0,0,0,0,0,0,0,0,0])
            if aircraft[10]=='M':
                aircraft[12]=2
            elif aircraft[10]=='H':
                aircraft[12]=3
    main(name,nodes,edges,aircrafts,multiCosts,dbases,heurDict,conflictingEdges,preference,evenSelection,rwyEdges=rwyEdgesDict,rwyExits=rwyExitsDict, path_edges=path_edges)
    "name: the airport and the problem scenario; nodes; edges; aircrafts"
    
