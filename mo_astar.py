#3.2.2015
#18.8.2017 adaptation to airport
#18.05.2018 adaptation to transit

import networkx as nx
from landmarks import expandSegments
from database import calculateEdgeTimes
#from sets import Set
from pareto_test import pareto_front_np
from landmarks_kqpptw import expandSegments_kqpptw
from landmarks_kqpptw import expandSegments_sim
from landmarks_transit import expandSegments_transit
from databaseTransit import calculateEdgeTimesTransit
from database import calculateEdgeTimes_sim
from database import calculateEdgeTimes_sim2
from database import calculateEdgeTimes_sim3
from database import calculateEdgeTimes_sim_constant


def getEdge(start_node,end_node,edges):
    e = None
    for edge in edges:
        if start_node in edge[1:3] and end_node in edge[1:3]:
            e = edge
            break
    return e

def isTurn(turns,edge_id):
    
    if str(edge_id) in turns:
        return True
    else:
        return False

    
    return rturn

def Namoa(G,H,start_node,end_node,verbose=False):
    
    def F(exact,H):
        result = []
        for i,x in enumerate(exact):
            result.append(x+H[i])
        return result

    def domination(self, other):
    #    if len(self) != len(other):
    #        raise NotImplementedError
    #    else:
        not_worse = True
        strictly_better = False
        for x, y in zip(self, other):
    #            if m:
    #                if x > y:
    #                    not_worse = False
    #                elif y > x:
    #                    strictly_better = True
            #print x,y
            if x > y:
                not_worse = False
            elif y > x:
                strictly_better = True
        return not_worse and strictly_better  
    def global_f(buf2):
        #print buf2
        global_front = []
        
        solutionsx = buf2
        #print 'solutionsx', len(solutionsx)
        for solution_y in solutionsx:
            y_is_dominated = False
        #    print solution_y
            for solution_x in solutionsx:
                if (domination(solution_x[2], solution_y[2])== True):
                    y_is_dominated = True
                    #print "x dominates y = ", solution_x, solution_y
                    break
            if (y_is_dominated == False)  and (solution_y not in global_front):
                global_front.append(solution_y)
                #print solutionsy[solutionsx.index(solution_y)]
        #print "x dominates y = ",domination([3,2],[4,4])
    #    print " "
        #print "global_front", global_front
        return global_front
    if verbose==True:
        print(G.nodes(data=True))
        print(G.edges(data=True))

    SG=nx.DiGraph()
    SG.add_node(start_node)
    G_closed = {}
    G_open = {start_node:[(0,0)]}
    Open = [(start_node,(0,0),F((0,0),H[start_node]))]

    Goaln = []
    Costs = []

    while len(Open)>0:
        #path selection
        if verbose==True:
            print('Open', Open)
        non_dom = global_f(Open)
        if len(non_dom)==1:
            selected = non_dom[0]
        else:
            selected = sorted(non_dom, key=lambda x: x[1][0])[0]
        Open.remove(selected)
        if selected[0] in G_closed:
            G_closed[selected[0]].append(selected[1])
        else:    
            G_closed[selected[0]]=[selected[1]]
        if verbose==True:
            print('deleting', selected[0], G_open[selected[0]], 'from G_open')
        if len(G_open[selected[0]])>1:
            G_open[selected[0]].remove(selected[1])
        else:
            del G_open[selected[0]]
        if verbose==True:
            print('selected, G_open, G_closed', selected, G_open, G_closed)
        
        #solution recording
        if selected[0]==end_node:
            Goaln.append(selected[0])
            Costs.append(selected[1])
            Openx = [x for x in Open]
            for soli,sol in enumerate(Open):
                #print soli,sol 
                if domination(selected[1],sol[2])==True:
                    if verbose==True:
                        print(selected[1],' dominates ',sol[2], ',removed from Open')
                    Openx.remove(sol)
            Open = [x for x in Openx]
            continue
        else: #path expansion
            for successor in G.neighbors(selected[0]):
                if verbose==True:
                    print('successor m', successor)
                cost_m = (selected[1][0] +G[selected[0]][successor]['c'][0], selected[1][1] +G[selected[0]][successor]['c'][1])
                if verbose==True:
                    print('g_m', cost_m)
                
                if successor not in SG:
                    for cost_sol in Costs:
                        if domination(cost_sol,F(cost_m,H[successor]))==True:
                            if verbose==True:
                                print('b1')
                            break
                    else:
                        Open.append([successor,cost_m,F(cost_m,H[successor])])
                        if verbose==True:
                            print(successor, 'added to Open1', cost_m)
                        SG.add_edge(successor,selected[0],c=[cost_m])
                        if verbose==True:
                            print('SG', SG.edges(data=True))
                        if successor in G_open:
                            G_open[successor].append(cost_m)
                        else:
                            G_open[successor]=[cost_m]
#                        G_closed[successor]=[]
    #                print 'b2'
    #                break
    #            elif successor in G_open and successor in G_closed:
    #                print 'successor in G_open and successor in G_closed'
                else:
                    grouped = []
                    if successor in G_open: 
    #                    print G_open[successor], G_open
                        grouped = grouped+G_open[successor]
                        if cost_m in G_open[successor]:
                            if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                SG[successor][selected[0]]['c'].append(cost_m)
                            else:
                                SG.add_edge(successor,selected[0],c=[cost_m])
                            
                            if verbose==True:
                                print('added to SG', successor,selected[0],cost_m)
                            
    #                    print 'b3'
    #                    break
                    if successor in G_closed:
                        grouped = grouped+G_closed[successor]
                        if cost_m in G_closed[successor]:
                            if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                SG[successor][selected[0]]['c'].append(cost_m)
                            else:
                                SG.add_edge(successor,selected[0],c=[cost_m])
                            
                            if verbose==True:
                                print('added to SG', successor,selected[0],cost_m)
                            
    #            elif successor in G_open:
    #                if cost_m in G_open[successor]:
    #                    SG.add_edge(successor,selected[0],c=cost_m)
    #            elif successor in G_closed:
    #                if cost_m in G_closed[successor]:
    #                    SG.add_edge(successor,selected[0],c=cost_m)  
                
                    for vector in grouped:
                        if domination(vector,cost_m)==True:
                            if verbose==True:
                                print('b4')
                            break
                    else:
                        if successor in G_open:
                            for vector1 in G_open[successor]:
                                if domination(cost_m,vector1)==True:
                                    G_open[successor].remove(vector1)
                                    if verbose==True:
                                        print(successor,  'removed from G_open', vector1)
                                    if [successor,vector1,F(vector1,H[successor])] in Open:
                                        Open.remove([successor,vector1,F(vector1,H[successor])])
                                        if verbose==True:
                                            print(successor,  'removed from Open', vector1)
                        if successor in G_closed:
                            for vector2 in G_closed[successor]:
                                if domination(cost_m,vector2)==True:
                                    G_closed[successor].remove(vector2)
                                    if verbose==True:
                                        print(successor,  'removed from G_closed',vector2)
                                    
                        for cost_sol in Costs:
                            if domination(cost_sol,F(cost_m,H[successor]))==True:
                                if [successor,cost_m,F(cost_m,H[successor])] in Open:
                                    Open.remove([successor,cost_m,F(cost_m,H[successor])])
                                if verbose==True:
                                    print('b5')
                                break
                        else:
                            Open.append([successor,cost_m,F(cost_m,H[successor])])
                            if verbose==True:
                                print(successor, 'added to Open2', cost_m)
                            if successor in G_open:
                                G_open[successor].append(cost_m)
                            else:
                                G_open[successor] = [cost_m]
                            if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                SG[successor][selected[0]]['c'].append(cost_m)
                            else:
                                SG.add_edge(successor,selected[0],c=[cost_m])
                            if verbose==True:
                                print('added to SG', successor,selected[0],cost_m)
    #                    print 'b6'
    #                    break
            else:
                continue
            continue
    return SG,Costs,Goaln
#@profile
def airportNamoa(G,H,aircraft,nodes,edges, turns,dbases,EdgeSuccessors,start_node,end_node,segmentsDict,verbose=False):
    turns_flat = set([val for turn in turns for val in turn[0]])
    #print 'turns_flat', turns_flat
    def F(exact,H):
        result = []
        for i,x in enumerate(exact):
            result.append(x+H[i])
        return result

    def domination(self, other):
    #    if len(self) != len(other):
    #        raise NotImplementedError
    #    else:
        not_worse = True
        strictly_better = False
        #originally for x,y in zip(self, other):
        #removed for eficiency, only 2 objectives
        for x, y in ((self[0],other[0]),(self[1],other[1])):
            
    #            if m:
    #                if x > y:
    #                    not_worse = False
    #                elif y > x:
    #                    strictly_better = True
            #print x,y
            if x > y:
                not_worse = False
            elif y > x:
                strictly_better = True
        return not_worse and strictly_better  
    def global_f(buf2):
        #print buf2
        global_front = []
        
        solutionsx = buf2
        #print 'solutionsx', len(solutionsx)
        for solution_y in solutionsx:
            y_is_dominated = False
        #    print solution_y
            for solution_x in solutionsx:
                if (domination(solution_x[2], solution_y[2])== True):
                    y_is_dominated = True
                    #print "x dominates y = ", solution_x, solution_y
                    break
            if (y_is_dominated == False)  and (solution_y not in global_front):
                global_front.append(solution_y)
                #print solutionsy[solutionsx.index(solution_y)]
        #print "x dominates y = ",domination([3,2],[4,4])
    #    print " "
        #print "global_front", global_front
        return global_front
    if verbose==True:
        print(G.nodes(data=True))
        print(G.edges(data=True))

    SG=nx.DiGraph()
    SG.add_node(start_node)
    G_closed = {}
    G_open = {start_node:[(0,0)]}
    Open = [(start_node,(0,0),F((0,0),H[start_node]))]

    Goaln = []
    Costs = []
    
    

    while len(Open)>0:
        #path selection
        if verbose==True:
            print('Open', Open)
        non_dom = pareto_front_np(Open)
        if len(non_dom)==1:
            selected = non_dom[0]
        else:
            selected = sorted(non_dom, key=lambda x: x[1][0])[0]
        Open[:] = [item for item in Open if item != selected]
        if selected[0] in G_closed:
            G_closed[selected[0]].append(selected[1])
        else:    
            G_closed[selected[0]]=[selected[1]]
        if verbose==True:
            print('deleting', selected[0], G_open, G_open[selected[0]], 'from G_open')
        if len(G_open[selected[0]])>1:
            G_open[selected[0]][:] = [item for item in G_open[selected[0]] if item != selected[1]]
        else:
            del G_open[selected[0]]
        if verbose==True:
            print('selected, G_open, G_closed', selected, G_open, G_closed)
            if selected[0]=='2292':
                print('xxx')
        
        #solution recording
        if selected[0]==end_node:
            Goaln.append(selected[0])
            Costs.append(selected[1])
            Openx = [x for x in Open]
            for soli,sol in enumerate(Open):
                #print soli,sol 
                if domination(selected[1],sol[2])==True:
                    if verbose==True:
                        print(selected[1],' dominates ',sol[2], ',removed from Open')
                    Openx.remove(sol)
            Open = [x for x in Openx]
            continue
        else: #path expansion
            #generate segments from node
            
            #
            for successorNode in G.neighbors(selected[0]):
                current_edge = getEdge(selected[0],successorNode,edges)
                current_edge = [current_edge[0], selected[0],successorNode, current_edge[3], current_edge[4], current_edge[5]]
                if current_edge[0] in segmentsDict:
                    segments=segmentsDict[current_edge[0]][successorNode]
                else:
                    segments=expandSegments(current_edge,nodes,edges,turns_flat,EdgeSuccessors)
                    print('expand', current_edge)
                if verbose==True:
                    print('G.neighbors(selected[0])', [s for s in G.neighbors(selected[0])])
                    print('successor_node', successorNode)
                    print('current_edge', current_edge)
                    print('segments', segments)
                for segment in segments:
                    if verbose==True:
                        print('segment',segment)
                    if len(segment)>1:
                        if segment[-1][1] not in segment[-2][1:3]:
                            successor = segment[-1][1]
                        else:
                            successor = segment[-1][2]
                    else:
                        successor = successorNode
                    segmentLen = sum([float(e[4]) for e in segment])
                    
                    acft_type=aircraft[1]
                    if int(aircraft[12])==3:
                        weight_category='heavy'
                    else:
                        weight_category='medium'
                    startTime=float(aircraft[4][1])
                    
                    #print 't', isTurn(turns,segment[0][0]), segment
                    if selected[0] == start_node and acft_type=='departure':
                        #breakaway if departure
                        initial_v = 0
                        segment_type = 1
                        end_v=5.14
                        dbase=dbases[weight_category]['breakaway']
                        dbEntry=dbase[round(segmentLen)]
                    elif len(segment)==1 and isTurn(turns_flat,segment[0][0])==True:
                        #turn
                        initial_v=5.14
                        segment_type=2
                        end_v=5.14
                        dbEntry=[0,0,0,0,0,0,0,0,0,0]
                    elif successor == end_node:
                        #last segment , holding
                        initial_v=5.14
                        segment_type=3
                        end_v=0  
                        dbase=dbases[weight_category]['hold']
                        dbEntry=dbase[round(segmentLen)]                        
                    else:
                        initial_v=5.14
                        segment_type=1
                        end_v=5.14  
                        dbase=dbases[weight_category]['straight']
                        dbEntry=dbase[round(segmentLen)]
                    if verbose==True:
                        print('segment_info:', initial_v,end_v,segmentLen,segment_type, dbEntry)
                    objSeg,pop,extrapop,validSols,edgeTimes= calculateEdgeTimes(startTime+selected[1][0],[0,initial_v,end_v,segmentLen,segment_type,0],dbEntry,weight_category,segment,G)
                    if verbose==True:
                        print('successor m', successor)
                        print('objSeg', objSeg)
                        print('validSols', validSols)
                        print('edgeTimes', edgeTimes)
                    #remove solutions which violate time windows
                    objSeg[:]=[obj for i,obj in enumerate(objSeg) if validSols[i]==True]
                    for e in edgeTimes:
                        edgeTimes[e][:]=[et for i,et in enumerate(edgeTimes[e]) if validSols[i]==True]
                    
                    for iobj,objective in enumerate(objSeg[:1]):
                        #cost_m = (selected[1][0] +G[selected[0]][successor]['c'][0], selected[1][1] +G[selected[0]][successor]['c'][1])
                        
                        cost_m=(selected[1][0]+objective[0],selected[1][1]+objective[1])#objective[:2]
                        if verbose==True:
                            print('g_m', cost_m)
                        
                        if successor not in SG:
                            for cost_sol in Costs:
                                if domination(cost_sol,F(cost_m,H[successor]))==True:
                                    if verbose==True:
                                        print('b1')
                                    break
                            else:
                                Open.append([successor,cost_m,F(cost_m,H[successor])])
                                if verbose==True:
                                    print(successor, 'added to Open1', cost_m)
                                SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[edgeTimes])
                                if verbose==True:
                                    print('SG', SG.edges(data=True))
                                if successor in G_open:
                                    G_open[successor].append(cost_m)
                                else:
                                    G_open[successor]=[cost_m]
        #                        G_closed[successor]=[]
            #                print 'b2'
            #                break
            #            elif successor in G_open and successor in G_closed:
            #                print 'successor in G_open and successor in G_closed'
                        else:
                            grouped = []
                            if successor in G_open: 
            #                    print G_open[successor], G_open
                                grouped = grouped+G_open[successor]
                                if cost_m in G_open[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(edgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[edgeTimes])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #                    print 'b3'
            #                    break
                            if successor in G_closed:
                                grouped = grouped+G_closed[successor]
                                if cost_m in G_closed[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(edgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[edgeTimes])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #            elif successor in G_open:
            #                if cost_m in G_open[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)
            #            elif successor in G_closed:
            #                if cost_m in G_closed[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)  
                        
                            for vector in grouped:
                                if domination(vector,cost_m)==True:
                                    if verbose==True:
                                        print('b4')
                                    break
                            else:
                                if successor in G_open:
                                    for vector1 in G_open[successor]:
                                        if domination(cost_m,vector1)==True:
                                            G_open[successor].remove(vector1)
                                            if verbose==True:
                                                print(successor,  'removed from G_open', vector1)
                                            if [successor,vector1,F(vector1,H[successor])] in Open:
                                                Open.remove([successor,vector1,F(vector1,H[successor])])
                                                if verbose==True:
                                                    print(successor,  'removed from Open', vector1)
                                if successor in G_closed:
                                    for vector2 in G_closed[successor]:
                                        if domination(cost_m,vector2)==True:
                                            G_closed[successor].remove(vector2)
                                            if verbose==True:
                                                print(successor,  'removed from G_closed',vector2)
                                            
                                for cost_sol in Costs:
                                    if domination(cost_sol,F(cost_m,H[successor]))==True:
                                        if [successor,cost_m,F(cost_m,H[successor])] in Open:
                                            Open.remove([successor,cost_m,F(cost_m,H[successor])])
                                        if verbose==True:
                                            print('b5')
                                        break
                                else:
                                    Open.append([successor,cost_m,F(cost_m,H[successor])])
                                    if verbose==True:
                                        print(successor, 'added to Open2', cost_m)
                                    if successor in G_open:
                                        G_open[successor].append(cost_m)
                                    else:
                                        G_open[successor] = [cost_m]
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(edgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[edgeTimes])
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
            #                    print 'b6'
            #                    break
            else:
                continue
            continue
    #print 'G_open', G_open
    return SG,Costs,Goaln

def airportNamoa_transit(G,H,aircraft,nodes,edges, turns,dbases,EdgeSuccessors,start_node,end_node,segmentsDict,multiCosts=1,preference=[0,0,0],evenSelection=False,verbose=False):
    """
    requires database of speed profiles created by aircraft model
    """
    turns_flat = []
    xturns={e[0]:e for e in edges if e[5]=='turn'}
    #print 'turns_flat', turns_flat
    def F(exact,H):
        result = []
        for i,x in enumerate(exact):
            result.append(x+H[i])
        return result

    def domination(self, other):
        #if self[1]<other[1]:
            #return True
        #else:
            #return False
    #    if len(self) != len(other):
    #        raise NotImplementedError
    #    else:
        not_worse = True
        strictly_better = False
        #originally for x,y in zip(self, other):
        #removed for eficiency, only 2 objectives
        for x, y in ((self[0],other[0]),(self[1],other[1])):
            
    #            if m:
    #                if x > y:
    #                    not_worse = False
    #                elif y > x:
    #                    strictly_better = True
            #print x,y
            if x > y:
                not_worse = False
            elif y > x:
                strictly_better = True
        return not_worse and strictly_better  
    def global_f(buf2):
        #print buf2
        global_front = []
        
        solutionsx = buf2
        #print 'solutionsx', len(solutionsx)
        for solution_y in solutionsx:
            y_is_dominated = False
        #    print solution_y
            for solution_x in solutionsx:
                if (domination(solution_x[2], solution_y[2])== True):
                    y_is_dominated = True
                    #print "x dominates y = ", solution_x, solution_y
                    break
            if (y_is_dominated == False)  and (solution_y not in global_front):
                global_front.append(solution_y)
                #print solutionsy[solutionsx.index(solution_y)]
        #print "x dominates y = ",domination([3,2],[4,4])
    #    print " "
        #print "global_front", global_front
        return global_front
    def isTurn(turns,turn):
        #print 'turn', turn, (turn[2],turn[1],turn[0]),(turn in turns),(turn[2],turn[1],turn[0]) in turns, turns
        if turn in turns or (turn[2],turn[1],turn[0]) in turns:
            return True
        else:
            return False    
    if verbose==True:
        print(G.nodes(data=True))
        print(G.edges(data=True))

    xedges={e[0]:e for e in edges}
    SG=nx.DiGraph()
    SG.add_node(start_node)
    G_closed = {}
    G_open = {start_node:[(0,0,0)]}
    Open = [(start_node,(0,0,0),F((0,0,0),H[start_node]),None)]

    Goaln = []
    Costs = []
    #predecessor=None
    #current_edge=None

    while len(Open)>0:
        #path selection
        if verbose==True:
            print('Open', Open)
        non_dom = global_f(Open)
        if len(non_dom)==1:
            selected = non_dom[0]
        else:
            selected = sorted(non_dom, key=lambda x: x[1][0])[0]
        Open[:] = [item for item in Open if item != selected]
        if selected[0] in G_closed:
            G_closed[selected[0]].append(selected[1])
        else:    
            G_closed[selected[0]]=[selected[1]]
        if verbose==True:
            
            print('deleting', selected[0], G_open, G_open[selected[0]], 'from G_open')
        if len(G_open[selected[0]])>1:
            #G_open[selected[0]][:] = [item for item in G_open[selected[0]] if item != selected[1]]
            G_open[selected[0]].remove(selected[1])
        else:
            del G_open[selected[0]]
        if verbose==True:
            print('selected, G_open, G_closed', selected, G_open, G_closed)

        
        #solution recording
        if selected[0]==end_node:
            Goaln.append(selected[0])
            Costs.append(selected[1])
            Openx = [x for x in Open]
            for soli,sol in enumerate(Open):
                #print soli,sol 
                if domination(selected[1],sol[2])==True:
                    if verbose==True:
                        print(selected[1],' dominates ',sol[2], ',removed from Open')
                    Openx.remove(sol)
            Open = [x for x in Openx]
            continue
        else: #path expansion
            #generate segments from node
            
            #
            for successorNode in G.neighbors(selected[0]):
                predecessor=selected[3]
                if predecessor==successorNode: #no u-turn is allowed
                    continue
                current_edge = getEdge(selected[0],successorNode,edges)
                predecessor_edge = getEdge(predecessor,selected[0],edges)
                current_edge = [current_edge[0], selected[0],successorNode]+current_edge[3:]
                
                #test if this is a turn
                forward_node=successorNode
                if current_edge[5] == 'newShorter' or current_edge[5] == 'newLonger':
                    parentEdge = xedges[current_edge[6]]
                    if selected[0] == parentEdge[1]:
                        forward_node = parentEdge[2]
                    
                    else:
                        forward_node = parentEdge[1]
                #test if these are succesing newConnect edges, newConnect can only connect to turn
                if predecessor!=None:
                    if (predecessor_edge[5]=='newConnect' and  current_edge[5] != 'turn') or (current_edge[5] == 'newConnect' and predecessor_edge[5]!='turn'):
                        continue
                if verbose==True:
                    print('tx predecessor,selected[0],forward_node', predecessor,selected[0],forward_node, isTurn(turns,(predecessor,selected[0],forward_node)))
                if isTurn(turns,(predecessor,selected[0],forward_node))==True:
                    continue
                if current_edge[0] in segmentsDict:
                    segments=segmentsDict[current_edge[0]][successorNode]
                    
                else:
                    #print 'qqq',current_edge, predecessor
                    segments=expandSegments_transit(current_edge,nodes,edges,turns,EdgeSuccessors)
                    
                #if segments!=segmentsx or turns30 !=turns30x:
                    #print 'qqq',current_edge, predecessor, segments, segmentsx
                #turns_flat.extend(turns30)
                #print 'expand', current_edge,predecessor

                if verbose==True:
                    print('G.neighbors(selected[0])', [s for s in G.neighbors(selected[0])])
                    print('successor_node', successorNode)
                    print('current_edge', current_edge)
                    print('predecessor_edge', predecessor_edge)
                    print('predecessor', predecessor)
                    print('segments', segments)
                    
                for segment in segments:
                    if verbose==True:
                        pass
                        print('segment',segment)
                    if len(segment)>1:
                        if segment[-1][1] not in segment[-2][1:3]:
                            successor = segment[-1][1]
                            predNode = segment[-1][2]
                        else:
                            successor = segment[-1][2]
                            predNode = segment[-1][1]
                    else:
                        successor = successorNode
                        predNode = selected[0]
                    #check centre_node of parent_turn
                    if predecessor!=None:
                        if (current_edge[5] == 'newShorter' or current_edge[5] == 'newLonger') and (predecessor_edge[5] == 'newShorter' or predecessor_edge[5] == 'newLonger') and current_edge!=predecessor_edge:
                            if verbose==True:
                                print('centre_node', current_edge, predecessor_edge, xturns[current_edge[7]],  xturns[predecessor_edge[7]])
                            if xturns[current_edge[7]][7] == xturns[predecessor_edge[7]][7]:
                                continue
                    segmentLen = sum([float(e[4]) for e in segment])
                    #print 'segmentLen', segmentLen,'current_edge', current_edge
                    acft_type=aircraft[1]
                    if int(aircraft[12])==3:
                        weight_category='heavy'
                    else:
                        weight_category='medium'
                    startTime=float(aircraft[4][1])
                    
                    if current_edge[5]=='turn':
                        dbEntry=[dbases[weight_category]['turn'][int(current_edge[0])]]
                        segment_type=2
                    else:
                        #dbEntry=dbase[7000118781952885760][5]
                        length = 0
                        edgeLengths = []
                        segment_type=1
                        for edge_index,edge in enumerate(segment):
                            #in future version replace if edge_index==0 and edge[5]=='gate':
                            if edge_index==0 and edge[5]=='gate': #pushback is not counted
                                continue
                            if edge[5]!='newLonger':# newLonger edges have negative length
                                length +=float(edge[4])
                                
                            else:
                                length -=float(edge[4])
                                if len(edgeLengths)> 0 and length>0:
                                    edgeLengths.pop()
                                    edgeLengths.append(length)
                            if length<0:
                                edgeLengths.append(0)
                            else:
                                
                                edgeLengths.append(length)
                        #print 'seg', segment,len(edgeLengths), edgeLengths, length, hash(tuple(edgeLengths)) 
                        if len(edgeLengths)==0:
                            continue

                        if length>0:
                            segHash=hash(tuple(edgeLengths)) 
                            try:
                                dbEntry=dbases[weight_category]['straight'][segHash][5]
                            except KeyError:
                                print('Not_in_dbase', current_edge, segment, edgeLengths, segHash)
                                continue
                                #raise KeyError('Not_in_dbase')
                        else:
                            dbEntry=[['obj', ' 0', ' 0', ' 0',' edgeTimes']+['0']*len(edgeLengths)]*10
                            #raise ValueError('length<0')
                    #if selected[0] == start_node and acft_type=='departure':
                        ##breakaway if departure
                        #initial_v = 0
                        #segment_type = 1
                        #end_v=5.14
                        #dbase=dbases[weight_category]['breakaway']
                        #try:
                            #dbEntry=dbase[round(segmentLen)]
                        #except KeyError:
                            #dbEntry=[0,0,0,0,0,0,0,0,0,0]
                            #segment_type=2
                            #initial_v=5.14
                            #print 'Not_in_dbase_break', segmentLen, current_edge, segment
                    #elif len(segment)==1 and segment[0][0] in turns30:
                        ##turn
                        #initial_v=5.14
                        #segment_type=2
                        #end_v=5.14
                        #dbEntry=[0,0,0,0,0,0,0,0,0,0]
                    #elif successor == end_node:
                        ##last segment , holding
                        #initial_v=5.14
                        #segment_type=3
                        #end_v=0  
                        #dbase=dbases[weight_category]['hold']
                        #try:
                            #dbEntry=dbase[round(segmentLen)] 
                        #except KeyError:
                            #dbEntry=[0,0,0,0,0,0,0,0,0,0]
                            #segment_type=2
                            #print 'Not_in_dbase_hold', segmentLen, current_edge, segment                        
                    #else:
                        #initial_v=5.14
                        #segment_type=1
                        #end_v=5.14  
                        #dbase=dbases[weight_category]['straight']
                        #try:
                            #dbEntry=dbase[round(segmentLen)]
                        #except KeyError:
                            #segment_type=2
                            #dbEntry=[0,0,0,0,0,0,0,0,0,0]
                            #print 'Not_in_dbase_straight', segmentLen, current_edge, segment                        
                    if verbose==True:
                        pass
                        print('segment_info:', segmentLen,segment_type, dbEntry)
                    objSeg,_,_,validSols,edgeTimes= calculateEdgeTimesTransit(startTime+selected[1][0],[0,0,0,segmentLen,segment_type,0],dbEntry,weight_category,segment,G,multiCosts,preference,evenSelection)
                    if verbose==True:
                        print('successor m', successor)
                        print('objSeg', objSeg)
                        print('validSols', validSols)
                        print('edgeTimes', edgeTimes)
                    #remove solutions which violate time windows
                    objSeg[:]=[obj for i,obj in enumerate(objSeg) if validSols[i]==True]
                    for e in edgeTimes:
                        edgeTimes[e][:]=[et for i,et in enumerate(edgeTimes[e]) if validSols[i]==True]
                    selectedObjSeg=objSeg[:multiCosts]
                    if verbose==True:
                        print(('selectedObjSeg', selectedObjSeg))
                        
                        
                    for iobj,objective in enumerate(selectedObjSeg):
                        selectedEdgeTimes={}
                        #cost_m = (selected[1][0] +G[selected[0]][successor]['c'][0], selected[1][1] +G[selected[0]][successor]['c'][1])
                        
                        cost_m=(selected[1][0]+objective[0],selected[1][1]+objective[1],selected[1][2]+objective[2])#objective[:2]
                        for e in edgeTimes:
                            selectedEdgeTimes[e]=[edgeTimes[e][iobj]]                        
                        if verbose==True:
                            print('g_m', cost_m)
                        
                        if successor not in SG:
                            for cost_sol in Costs:
                                if domination(cost_sol,F(cost_m,H[successor]))==True:
                                    if verbose==True:
                                        print('b1')
                                    break
                            else:
                                Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
                                if verbose==True:
                                    print(successor, 'added to Open1', cost_m)
                                SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                if verbose==True:
                                    print('SG', SG.edges(data=True))
                                if successor in G_open:
                                    G_open[successor].append(cost_m)
                                else:
                                    G_open[successor]=[cost_m]
        #                        G_closed[successor]=[]
            #                print 'b2'
            #                break
            #            elif successor in G_open and successor in G_closed:
            #                print 'successor in G_open and successor in G_closed'
                        else:
                            grouped = []
                            if successor in G_open: 
            #                    print G_open[successor], G_open
                                grouped = grouped+G_open[successor]
                                if cost_m in G_open[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #                    print 'b3'
            #                    break
                            if successor in G_closed:
                                grouped = grouped+G_closed[successor]
                                if cost_m in G_closed[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #            elif successor in G_open:
            #                if cost_m in G_open[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)
            #            elif successor in G_closed:
            #                if cost_m in G_closed[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)  
                        
                            for vector in grouped:
                                if domination(vector,cost_m)==True:
                                    if verbose==True:
                                        print('b4')
                                    break
                            else:
                                if successor in G_open:
                                    for vector1 in G_open[successor]:
                                        if domination(cost_m,vector1)==True:
                                            G_open[successor].remove(vector1)
                                            if verbose==True:
                                                print(successor,  'removed from G_open', vector1)
                                            if [successor,vector1,F(vector1,H[successor])] in [oo[:3] for oo in Open]:
                                                Open[:]=[oo for oo in Open if oo[:3] != [successor,vector1,F(vector1,H[successor])]]
                                                if verbose==True:
                                                    print(successor,  'removed from Open', vector1)
                                if successor in G_closed:
                                    for vector2 in G_closed[successor]:
                                        if domination(cost_m,vector2)==True:
                                            G_closed[successor].remove(vector2)
                                            if verbose==True:
                                                print(successor,  'removed from G_closed',vector2)
                                            
                                for cost_sol in Costs:
                                    if domination(cost_sol,F(cost_m,H[successor]))==True:
                                        if [successor,cost_m,F(cost_m,H[successor]),predNode] in [oo[:3] for oo in Open]:
                                            Open[:]=[oo for oo in Open if oo[:3] !=[successor,cost_m,F(cost_m,H[successor])]]
                                        if verbose==True:
                                            print('b5')
                                        break
                                else:
                                    Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
                                    if verbose==True:
                                        print(successor, 'added to Open2', cost_m)
                                    if successor in G_open:
                                        G_open[successor].append(cost_m)
                                    else:
                                        G_open[successor] = [cost_m]
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
            #                    print 'b6'
            #                    break
            else:
                continue
            continue
    #print 'G_open', G_open
    return SG,Costs,Goaln

def airportNamoa_kqpptw(G,H,aircraft,nodes,edges, turns,dbases,EdgeSuccessors,start_node,end_node,segmentsDict,multiCosts=1,preference=[0,0,0],evenSelection=False,pathEdges=[],holding_enabled=False,verbose=False):
    """
    turns are implemented as in k-QPPTW
    """
    turns_flat = []
    #print 'turns_flat', turns_flat
    def F(exact,H):
        result = []
        for i,x in enumerate(exact):
            result.append(x+H[i])
        return result

    def domination(self, other,preference=[1,1,1]):
        #if self[0]*preference[0]+self[1]*preference[1]<other[0]*preference[0]+other[1]*preference[1]:
            #return True
        #else:
            #return False
    #    if len(self) != len(other):
    #        raise NotImplementedError
    #    else:
        not_worse = True
        strictly_better = False
        #originally for x,y in zip(self, other):
        #removed for eficiency, only 2 objectives
        #epsilon=0.01
        #for x, y in ((self[0],other[0]*(1-epsilon)),(self[1],other[1]*(1-epsilon))):        
        for x, y in ((self[0],other[0]),(self[1],other[1])):
            
    #            if m:
    #                if x > y:
    #                    not_worse = False
    #                elif y > x:
    #                    strictly_better = True
            #print x,y
            if x > y:
                not_worse = False
            elif y > x:
                strictly_better = True
        return not_worse and strictly_better  
    
    def domination_single(self, other, preference=[1,1,1]):
        """单目标支配判断"""
         # 计算加权成本
        cost_self = self[0] * preference[0] + self[1] * preference[1]
        cost_other = other[0] * preference[0] + other[1] * preference[1]
    
    # 单目标比较
        return cost_self < cost_other

    def global_f(buf2,preference):
        #print buf2
        global_front = []
        
        solutionsx = buf2
        #print 'solutionsx', len(solutionsx)
        for solution_y in solutionsx:
            y_is_dominated = False
        #    print solution_y
            for solution_x in solutionsx:
                if (domination(solution_x[2], solution_y[2],preference)== True):
                    y_is_dominated = True
                    #print "x dominates y = ", solution_x, solution_y
                    break
            if (y_is_dominated == False)  and (solution_y not in global_front):
                global_front.append(solution_y)
                #print solutionsy[solutionsx.index(solution_y)]
        #print "x dominates y = ",domination([3,2],[4,4])
    #    print " "
        #print "global_front", global_front
        return global_front
    if verbose==True:
        print(G.nodes(data=True))
        print(G.edges(data=True))

    SG=nx.DiGraph()
    SG.add_node(start_node)
    G_closed = {}
    G_open = {start_node:[(0,0)]}
    Open = [(start_node,(0,0),F((0,0),H[start_node]),None)]

    Goaln = []
    Costs = []
    infeasibleSols = 0
    #predecessor=None
    #current_edge=None

    while len(Open)>0:
        #path selection
        if verbose==True:
            print('Open', Open)
        non_dom = global_f(Open,preference)#pareto_front_np(Open)
        if len(non_dom)==1:
            selected = non_dom[0]
        else:
            selected = sorted(non_dom, key=lambda x: x[1][0])[0]
        Open[:] = [item for item in Open if item != selected]
        if selected[0] in G_closed:
            G_closed[selected[0]].append(selected[1])
        else:    
            G_closed[selected[0]]=[selected[1]]
        if verbose==True:
            
            print('deleting', selected[0], G_open, G_open[selected[0]], 'from G_open')
        if len(G_open[selected[0]])>1:
            #G_open[selected[0]][:] = [item for item in G_open[selected[0]] if item != selected[1]]
            G_open[selected[0]].remove(selected[1])
        else:
            del G_open[selected[0]]
        if verbose==True:
            print('selected, G_open, G_closed', selected, G_open, G_closed)
            if selected[0]=='3582':
                print('xxx')
        
        #solution recording
        if selected[0]==end_node:
            Goaln.append(selected[0])
            Costs.append(selected[1])
            Openx = [x for x in Open]
            for soli,sol in enumerate(Open):
                #print soli,sol 
                if domination(selected[1],sol[2],preference)==True:
                    if verbose==True:
                        print(selected[1],' dominates ',sol[2], ',removed from Open')
                    Openx.remove(sol)
            Open = [x for x in Openx]
            continue
        else: #path expansion
            #generate segments from node
            
            #
            for successorNode in G.neighbors(selected[0]):
                predecessor=selected[3]
                if predecessor==successorNode: #no u-turn is allowed
                    continue
                current_edge = getEdge(selected[0],successorNode,edges)
                current_edge = [current_edge[0], selected[0],successorNode, current_edge[3], current_edge[4], current_edge[5]]
                # ============================================
                # DEBUG: 检查节点10和22
                # ============================================
                if selected[0] in ['10', '22']:
                    print(f"\n[NAMOA DEBUG] At node {selected[0]}")
                    print(f"  Successor: {successorNode}")
                    print(f"  Predecessor: {predecessor}")
                    print(f"  Current edge: {current_edge[0]} ({current_edge[1]} -> {current_edge[2]})")
                    
                    # 检查segmentDict key
                    seg_key = current_edge[1] + 'x' + current_edge[2] + 'x' + str(predecessor)
                    print(f"  Segment key: {seg_key}")
                    print(f"  In segmentDict: {seg_key in segmentsDict}")
                
                # 改成：当successorNode是end_node时，强制重新生成
                if successorNode == end_node:
                    # 强制使用expandSegments_kqpptw重新生成
                    if selected[0] in ['10', '22']:
                        print(f"  Forcing expandSegments_kqpptw for end_node")
                    
                    segments, turns30 = expandSegments_kqpptw(
                        current_edge, nodes, edges, predecessor, EdgeSuccessors, end_node=end_node
                    )
                    
                elif current_edge[1]+'x'+current_edge[2]+'x'+str(predecessor) in segmentsDict:
                    segments, turns30 = segmentsDict[current_edge[1]+'x'+current_edge[2]+'x'+str(predecessor)]
                    
                    if selected[0] in ['10', '22']:
                        print(f"  Using cached segments: {len(segments)}")
                else:
                    if selected[0] in ['10', '22']:
                        print(f"  Calling expandSegments_kqpptw...")
                    
                    segments, turns30 = expandSegments_kqpptw(
                        current_edge, nodes, edges, predecessor, EdgeSuccessors, end_node=None
                    )
                #if segments!=segmentsx or turns30 !=turns30x:
                    #print 'qqq',current_edge, predecessor, segments, segmentsx
                #turns_flat.extend(turns30)
                #print 'expand', current_edge,predecessor

                if verbose==True:
                    print('G.neighbors(selected[0])', [s for s in G.neighbors(selected[0])])
                    print('successor_node', successorNode)
                    print('current_edge', current_edge)
                    print('predecessor', predecessor)
                    print('segments', segments)
                    
                for segment in segments:
                    # ============================================
                    # 插入点1: 在循环开始处
                    # ============================================
                    if selected[0] in ['10', '22'] and successorNode == '1952':
                        print(f"\n    [SEGMENT DEBUG] Processing segment:")
                        print(f"      Segment length: {len(segment)} edges")
                        if len(segment) > 0:
                            print(f"      First edge: {segment[0][0]}")
                            print(f"      Last edge: {segment[-1][0]}")
                    
                    if verbose==True:
                        pass
                        print('segment',segment)
                    if len(segment)>1:
                        if segment[-1][1] not in segment[-2][1:3]:
                            successor = segment[-1][1]
                            predNode = segment[-1][2]
                        else:
                            successor = segment[-1][2]
                            predNode = segment[-1][1]
                    else:
                        successor = successorNode
                        predNode = selected[0]
                        
                    # ============================================
                    # 新增: 特殊处理end_node
                    # ============================================
                    # ============================================
                    # 修正: 只在segment实际到达end_node时才覆盖
                    # ============================================
                    # ============================================
                    # 改进：强制successor并截断segment
                    # ============================================
                    forced_successor = False
                    
                    if successorNode == end_node:
                        contains_end = False
                        end_index = -1
                        
                        # 找到第一个包含end_node的边
                        for i, edge in enumerate(segment):
                            if end_node in [edge[1], edge[2]]:
                                contains_end = True
                                end_index = i
                                break
                        
                        if contains_end and end_index >= 0:
                            # 强制设置successor
                            successor = end_node
                            forced_successor = True
                            
                            # 截断segment
                            original_len = len(segment)
                            segment = segment[:end_index + 1]
                            
                            if selected[0] in ['10', '22'] and original_len != len(segment):
                                print(f"      [TRUNCATE] Segment truncated: {original_len} edges → {len(segment)} edges")
                                print(f"      Removed edges after reaching {end_node}")
                    
                    # 重新计算segmentLen（因为segment可能被截断了）
                    segmentLen = sum([float(e[4]) for e in segment])
                    
                            
                            
                    # ============================================
                    # 插入点2: successor计算后
                    # ============================================
                    if selected[0] in ['10', '22'] and successorNode == '1952':
                        print(f"      Computed successor: {successor}")
                        print(f"      Computed predNode: {predNode}")
                                          
                    segmentLen = sum([float(e[4]) for e in segment])
                    #print 'segmentLen', segmentLen,'current_edge', current_edge
                    acft_type=aircraft[1]
                    if int(aircraft[12])==3:
                        weight_category='heavy'
                    else:
                        weight_category='medium'
                    startTime=float(aircraft[4][1])
                    
                    #print 't', isTurn(turns,segment[0][0]), segment
                    if selected[0] == start_node and acft_type=='departure':
                        #breakaway if departure
                        initial_v = 0
                        segment_type = 1
                        end_v=5.14
                        dbase=dbases[weight_category]['breakaway']
                        try:
                            dbEntry=dbase[round(segmentLen)]
                                    # ← 加这里：检查查到的结果是不是全0
                            #if all(x == 0 for x in dbEntry):
                            #    print(f'WARNING: breakaway dbEntry all zeros for length {segmentLen}')
                            #    segment_type = 2
                            #    initial_v = 5.14
                        except KeyError:
                            dbEntry=[0,0,0,0,0,0,0,0,0,0]
                            segment_type=2
                            initial_v=5.14
                            print('Not_in_dbase_break', segmentLen, current_edge, segment)
                    elif len(segment)==1 and segment[0][0] in turns30:
                        #turn
                        initial_v=5.14
                        segment_type=2
                        end_v=5.14
                        dbEntry=[0,0,0,0,0,0,0,0,0,0]
                    elif successor == end_node and not forced_successor:  # ← 修改这里
                        #last segment , holding
                        initial_v=5.14
                        segment_type=3
                        end_v=0  
                        dbase=dbases[weight_category]['hold']
                        try:
                            dbEntry=dbase[round(segmentLen)] 
                        except KeyError:
                            dbEntry=[0,0,0,0,0,0,0,0,0,0]
                            segment_type=2
                            print('Not_in_dbase_hold', segmentLen, current_edge, segment)  
                    
                                         
                    elif successor == end_node and forced_successor:  # ← 新增这个分支
                        # 强制设置的end_node，使用straight类型
                        initial_v = 5.14
                        segment_type = 1
                        end_v = 5.14  # ← 保持速度，不减速到0
                        dbase = dbases[weight_category]['straight']
                        try:
                            dbEntry = dbase[round(segmentLen)]
                        except KeyError:
                            segment_type = 2
                            dbEntry = [0,0,0,0,0,0,0,0,0,0]
                            print('Not_in_dbase_straight', segmentLen, current_edge, segment)
                        
                    
                    else:
                        initial_v=5.14
                        segment_type=1
                        end_v=5.14  
                        dbase=dbases[weight_category]['straight']
                        try:
                            dbEntry=dbase[round(segmentLen)]
                        except KeyError:
                            segment_type=2
                            dbEntry=[0,0,0,0,0,0,0,0,0,0]
                            print('Not_in_dbase_straight', segmentLen, current_edge, segment)                        
                    if verbose==True:
                        pass
                        print('segment_info:', initial_v,end_v,segmentLen,segment_type, dbEntry)
                        
                    # ============================================
                    # 插入点3: 在调用calculateEdgeTimes之前
                    # ============================================
                    if selected[0] in ['10', '22'] and successorNode == '1952':
                        print(f"      Segment length: {segmentLen}")
                        print(f"      Segment type: {segment_type}")
                        print(f"      Initial_v: {initial_v}, End_v: {end_v}")
                        print(f"      Calling calculateEdgeTimes...")
                        # 原代码：objSeg, pop, extrapop, validSols, edgeTimes = calculateEdgeTimes(...)
# 改为：
                    objSeg, pop, extrapop, validSols, edgeTimes, solRange= calculateEdgeTimes(startTime+selected[1][0],[0,initial_v,end_v,segmentLen,segment_type,0],dbEntry,weight_category,segment,G,multiCosts,preference,evenSelection,pathEdges,holding_enabled)
    
    
                    # ============================================
                    # 插入点4: calculateEdgeTimes调用后
                    # ============================================
                    if selected[0] in ['10', '22'] and successorNode == '1952':
                        print(f"      calculateEdgeTimes returned:")
                        print(f"        objSeg length: {len(objSeg)}")
                        print(f"        validSols: {validSols}")
                        print(f"        validSols count: {sum(validSols)}/{len(validSols)}")
                    
                        
                    if verbose==True:
                        print('successor m', successor)
                        print('objSeg', objSeg)
                        print('validSols', validSols)
                        print('edgeTimes', edgeTimes)
                    #remove solutions which violate time windows
                    
                    if validSols[0]==False:
                        print('validSols-False')
                        print('successor_node', successorNode)
                        print('current_edge', current_edge) 
                    #print 'pathEdgesx', pathEdges
                    for e in segment:
                        if e[0] not in pathEdges:
                            break
                    else:
                        print('segment', segment)
                    infeasibleSols+=(len(validSols)-sum(validSols))
                    objSeg[:]=[obj for i,obj in enumerate(objSeg) if validSols[i]==True]
                    for e in edgeTimes:
                        edgeTimes[e][:]=[et for i,et in enumerate(edgeTimes[e]) if validSols[i]==True]
                        
                    # ============================================
                    # 插入点5: 过滤后
                    # ============================================
                    if selected[0] in ['10', '22'] and successorNode == '1952':
                        print(f"      After filtering:")
                        print(f"        objSeg length: {len(objSeg)}")
                        
                        
                    selectedObjSeg=objSeg[:multiCosts]
                    
                    # ============================================
                    # 插入点6: selectedObjSeg计算后
                    # ============================================
                    if selected[0] in ['10', '22'] and successorNode == '1952':
                        print(f"      selectedObjSeg length: {len(selectedObjSeg)}")
                        
                        if len(selectedObjSeg) == 0:
                            print(f"      [CRITICAL] selectedObjSeg is EMPTY!")
                            print(f"        This segment was REJECTED")
                            print(f"        Reason: All solutions invalid")
                        else:
                            print(f"      [OK] Will add to Open/SG")
                            
                    
                    if verbose==True:
                        print(('selectedObjSeg', selectedObjSeg))
                        
                        
                    for iobj,objective in enumerate(selectedObjSeg):
                        selectedEdgeTimes={}
                        #cost_m = (selected[1][0] +G[selected[0]][successor]['c'][0], selected[1][1] +G[selected[0]][successor]['c'][1])
                        
                        cost_m=(selected[1][0]+objective[0],selected[1][1]+objective[1])#objective[:2]
                        for e in edgeTimes:
                            selectedEdgeTimes[e]=[edgeTimes[e][iobj]]                        
                        if verbose==True:
                            print('g_m', cost_m)
                        
                        if successor not in SG:
                            for cost_sol in Costs:
                                if domination(cost_sol,F(cost_m,H[successor]),preference)==True:
                                    if verbose==True:
                                        print('b1')
                                    break
                            else:
                                Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
                                if verbose==True:
                                    print(successor, 'added to Open1', cost_m)
                                    # 然后在存储到SG的时候加入solRange信息：

# 找到所有SG.add_edge的地方，都需要加入：
# 原代码（有3个地方）：SG.add_edge(successor, selected[0], c=[cost_m], obj=[objective], et=[selectedEdgeTimes])
# 改为：
                                SG.add_edge(successor, selected[0], 
                                            c=[cost_m], 
                                            obj=[objective], 
                                            et=[selectedEdgeTimes],
                                            sr=[solRange[iobj]],        # ← 新增：选择的方案索引
                                            seg=[segment],            # ← 新增：segment的边序列
                                            seg_type=[segment_type])      # ← 加这行
    
                                if verbose==True:
                                    print('SG', SG.edges(data=True))
                                if successor in G_open:
                                    G_open[successor].append(cost_m)
                                else:
                                    G_open[successor]=[cost_m]
        #                        G_closed[successor]=[]
            #                print 'b2'
            #                break
            #            elif successor in G_open and successor in G_closed:
            #                print 'successor in G_open and successor in G_closed'
                        else:
                            grouped = []
                            if successor in G_open: 
            #                    print G_open[successor], G_open
                                grouped = grouped+G_open[successor]
                                if cost_m in G_open[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                        SG[successor][selected[0]]['sr'].append(solRange[iobj])   # ← 新增
                                        SG[successor][selected[0]]['seg'].append(segment)         # ← 新增
                                        SG[successor][selected[0]]['seg_type'].append(segment_type)  # ← 加这行
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes],sr=[solRange[iobj]],seg=[segment],seg_type=[segment_type])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #                    print 'b3'
            #                    break
                            if successor in G_closed:
                                grouped = grouped+G_closed[successor]
                                if cost_m in G_closed[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                        SG[successor][selected[0]]['sr'].append(solRange[iobj])   # ← 新增
                                        SG[successor][selected[0]]['seg'].append(segment)         # ← 新增
                                        SG[successor][selected[0]]['seg_type'].append(segment_type)  # ← 加这行
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes],sr=[solRange[iobj]],seg=[segment],seg_type=[segment_type])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #            elif successor in G_open:
            #                if cost_m in G_open[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)
            #            elif successor in G_closed:
            #                if cost_m in G_closed[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)  
                        
                            for vector in grouped:
                                if domination(vector,cost_m,preference)==True:
                                    if verbose==True:
                                        print('b4')
                                    break
                            else:
                                if successor in G_open:
                                    for vector1 in G_open[successor]:
                                        if domination(cost_m,vector1,preference)==True:
                                            G_open[successor].remove(vector1)
                                            if verbose==True:
                                                print(successor,  'removed from G_open', vector1)
                                            if [successor,vector1,F(vector1,H[successor])] in [oo[:3] for oo in Open]:
                                                Open[:]=[oo for oo in Open if oo[:3] != [successor,vector1,F(vector1,H[successor])]]
                                                if verbose==True:
                                                    print(successor,  'removed from Open', vector1)
                                if successor in G_closed:
                                    for vector2 in G_closed[successor]:
                                        if domination(cost_m,vector2,preference)==True:
                                            G_closed[successor].remove(vector2)
                                            if verbose==True:
                                                print(successor,  'removed from G_closed',vector2)
                                            
                                for cost_sol in Costs:
                                    if domination(cost_sol,F(cost_m,H[successor]),preference)==True:
                                        if [successor,cost_m,F(cost_m,H[successor]),predNode] in [oo[:3] for oo in Open]:
                                            Open[:]=[oo for oo in Open if oo[:3] !=[successor,cost_m,F(cost_m,H[successor])]]
                                        if verbose==True:
                                            print('b5')
                                        break
                                else:
                                    Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
                                    if verbose==True:
                                        print(successor, 'added to Open2', cost_m)
                                    if successor in G_open:
                                        G_open[successor].append(cost_m)
                                    else:
                                        G_open[successor] = [cost_m]
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                        SG[successor][selected[0]]['sr'].append(solRange[iobj])   # ← 新增
                                        SG[successor][selected[0]]['seg'].append(segment)         # ← 新增
                                        SG[successor][selected[0]]['seg_type'].append(segment_type)  # ← 加这行
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes],sr=[solRange[iobj]],seg=[segment],seg_type=[segment_type])
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
            #                    print 'b6'
            #                    break
            else:
                continue
            continue
    #print 'G_open', G_open
    print('infeasibleSols', infeasibleSols)
    return SG,Costs,Goaln

def airportNamoa_sim(G,H,aircraft,nodes,edges, turns,dbases,EdgeSuccessors,start_node,end_node,segmentsDict,multiCosts=1,preference=[0,0,0],evenSelection=False,pathEdges=[],holding_enabled=False,verbose=False):
    """
    turns are implemented as in sim
    """
    #rwy_holding_edges = ['2', '5', '10', '14', '77', '81', '87', '99', '103', '107', '151', '158', '162', '229', '234', '248', '261', '265']#cgk
    rwy_holding_edges = ['904','1133','1140','1139','1066','1158','1176','1167','52','1190','1186','1204','1206','1212','1223']#stn_
    turns_flat = []
    xnodes={n[0]:n for n in nodes}
    #print 'turns_flat', turns_flat
    def F(exact,H):
        result = []
        for i,x in enumerate(exact):
            result.append(x+H[i])
        return result

    def domination(self, other,preference=[1,1,1]):
        #if self[0]*preference[0]+self[1]*preference[1]<other[0]*preference[0]+other[1]*preference[1]:
            #return True
        #else:
            #return False
    #    if len(self) != len(other):
    #        raise NotImplementedError
    #    else:
        not_worse = True
        strictly_better = False
        #originally for x,y in zip(self, other):
        #removed for eficiency, only 2 objectives
        for x, y in ((self[0],other[0]),(self[1],other[1])):
            
    #            if m:
    #                if x > y:
    #                    not_worse = False
    #                elif y > x:
    #                    strictly_better = True
            #print x,y
            if x > y:
                not_worse = False
            elif y > x:
                strictly_better = True
        return not_worse and strictly_better  
    def global_f(buf2,preference):
        #print buf2
        global_front = []
        
        solutionsx = buf2
        #print 'solutionsx', len(solutionsx)
        for solution_y in solutionsx:
            y_is_dominated = False
        #    print solution_y
            for solution_x in solutionsx:
                if (domination(solution_x[2], solution_y[2],preference)== True):
                    y_is_dominated = True
                    #print "x dominates y = ", solution_x, solution_y
                    break
            if (y_is_dominated == False)  and (solution_y not in global_front):
                global_front.append(solution_y)
                #print solutionsy[solutionsx.index(solution_y)]
        #print "x dominates y = ",domination([3,2],[4,4])
    #    print " "
        #print "global_front", global_front
        return global_front
    if verbose==True:
        print(G.nodes(data=True))
        print(G.edges(data=True))

    SG=nx.DiGraph()
    SG.add_node(start_node)
    G_closed = {}
    G_open = {start_node:[(0,0)]}
    Open = [(start_node,(0,0),F((0,0),H[start_node]),None)]

    Goaln = []
    Costs = []
    infeasibleSols = 0
    #predecessor=None
    #current_edge=None

    while len(Open)>0:
        #path selection
        if verbose==True:
            print('Open', Open)
        non_dom = global_f(Open,preference)#pareto_front_np(Open)
        if len(non_dom)==1:
            selected = non_dom[0]
        else:
            selected = sorted(non_dom, key=lambda x: x[1][0])[0]
        Open[:] = [item for item in Open if item != selected]
        if selected[0] in G_closed:
            G_closed[selected[0]].append(selected[1])
        else:    
            G_closed[selected[0]]=[selected[1]]
        if verbose==True:
            
            print('deleting', selected[0], G_open, G_open[selected[0]], 'from G_open')
        if len(G_open[selected[0]])>1:
            #G_open[selected[0]][:] = [item for item in G_open[selected[0]] if item != selected[1]]
            G_open[selected[0]].remove(selected[1])
        else:
            del G_open[selected[0]]
        if verbose==True:
            print('selected, G_open, G_closed', selected, G_open, G_closed)
        
        #solution recording
        if selected[0]==end_node:
            Goaln.append(selected[0])
            Costs.append(selected[1])
            Openx = [x for x in Open]
            for soli,sol in enumerate(Open):
                #print soli,sol 
                if domination(selected[1],sol[2],preference)==True:
                    if verbose==True:
                        print(selected[1],' dominates ',sol[2], ',removed from Open')
                    Openx.remove(sol)
            Open = [x for x in Openx]
            continue
        else: #path expansion
            #generate segments from node
            
            #
            for successorNode in G.neighbors(selected[0]):
                predecessor=selected[3]
                if predecessor==successorNode: #no u-turn is allowed
                    continue
                current_edge = getEdge(selected[0],successorNode,edges)
                current_edge = [current_edge[0], selected[0],successorNode, current_edge[3], current_edge[4], current_edge[5]]
                if current_edge[1]+'x'+current_edge[2]+'x'+str(predecessor) in segmentsDict:
                    segments,turns30=segmentsDict[current_edge[1]+'x'+current_edge[2]+'x'+str(predecessor)]
                    
                else:
                    
                    segments,turns30=expandSegments_sim(current_edge,nodes,edges,predecessor,EdgeSuccessors)
                #if segments!=segmentsx or turns30 !=turns30x:
                    #print 'qqq',current_edge, predecessor, segments, segmentsx
                #turns_flat.extend(turns30)
                #print 'expand', current_edge,predecessor

                if verbose==True:
                    print('G.neighbors(selected[0])', [s for s in G.neighbors(selected[0])])
                    print('successor_node', successorNode)
                    print('current_edge', current_edge)
                    print('predecessor', predecessor)
                    print('segments', segments)
                    
                for segment in segments:
                    if verbose==True:
                        pass
                        print('segment',segment)
                    if len(segment)>1:
                        if segment[-1][1] not in segment[-2][1:3]:
                            successor = segment[-1][1]
                            predNode = segment[-1][2]
                        else:
                            successor = segment[-1][2]
                            predNode = segment[-1][1]
                    else:
                        successor = successorNode
                        predNode = selected[0]
                        
                    segmentLen = sum([float(e[4]) for e in segment])
                    #print 'segmentLen', segmentLen,'current_edge', current_edge
                    acft_type=aircraft[1]
                    if int(aircraft[12])==3:
                        weight_category='heavy'
                    else:
                        weight_category='medium'
                    startTime=float(aircraft[4][1])
                    
                    #print 't', isTurn(turns,segment[0][0]), segment
                    if selected[0] == start_node and acft_type=='departure':
                        #breakaway if departure
                        initial_v = 0
                        segment_type = 1
                        end_v=5.14
                        dbase=dbases[weight_category]['breakaway']
                        try:
                            dbEntry=dbase[round(segmentLen)]
                        except KeyError:
                            try:
                                dbEntry=dbase[round(segmentLen+1)]
                            except KeyError:
                                dbEntry=[0,0,0,0,0,0,0,0,0,0]
                                segment_type=2
                                initial_v=5.14
                                print('Not_in_dbase_break', segmentLen, current_edge, segment)
                    elif len(segment)==1 and segment[0][0] in turns30:
                        ##turn
                        initial_v=5.14
                        segment_type=2
                        end_v=5.14
                        dbEntry=[0,0,0,0,0,0,0,0,0,0]
                    elif successor == end_node or segment[-1][0] in rwy_holding_edges:
                        #last segment , holding
                        initial_v=5.14
                        segment_type=3
                        end_v=0  
                        dbase=dbases[weight_category]['hold']
                        try:
                            dbEntry=dbase[round(segmentLen)] 
                        except KeyError:
                            try:
                                dbEntry=dbase[round(segmentLen+1)]
                            except KeyError: 
                                try:
                                    dbEntry=dbase[round(segmentLen-1)]
                                except KeyError:
                                    dbEntry=[0,0,0,0,0,0,0,0,0,0]
                                    segment_type=2
                                    print('Not_in_dbase_hold', segmentLen, current_edge, segment)                        
                    else:
                        initial_v=5.14
                        segment_type=1
                        end_v=5.14  
                        dbase=dbases[weight_category]['straight']
                        try:
                            dbEntry=dbase[round(segmentLen)]
                        except KeyError:
                            try:
                                dbEntry=dbase[round(segmentLen+1)]
                            except KeyError:                            
                                segment_type=2
                                dbEntry=[0,0,0,0,0,0,0,0,0,0]
                                print('Not_in_dbase_straight', segmentLen, current_edge, segment)                        
                    if verbose==True:
                        pass
                        print('segment_info:', initial_v,end_v,segmentLen,segment_type, dbEntry)
                    objSeg,pop,extrapop,validSols,edgeTimes= calculateEdgeTimes_sim2(startTime+selected[1][0],[0,initial_v,end_v,segmentLen,segment_type,0],dbEntry,weight_category,segment,G,multiCosts,preference,evenSelection,pathEdges,holding_enabled,xnodes)
                    if verbose==True:
                        print('successor m', successor)
                        print('objSeg', objSeg)
                        print('validSols', validSols)
                        print('edgeTimes', edgeTimes)
                    #remove solutions which violate time windows
                    
                    if validSols[0]==False:
                        print('validSols-False')
                        print('successor_node', successorNode)
                        print('current_edge', current_edge) 
                    #print 'pathEdgesx', pathEdges
                    #for e in segment:
                        #if e[0] not in pathEdges:
                            #break
                    #else:
                        #print 'segment', segment
                    infeasibleSols+=(len(validSols)-sum(validSols))
                    objSeg[:]=[obj for i,obj in enumerate(objSeg) if validSols[i]==True]
                    for e in edgeTimes:
                        edgeTimes[e][:]=[et for i,et in enumerate(edgeTimes[e]) if validSols[i]==True]
                    selectedObjSeg=objSeg[:multiCosts]
                    if verbose==True:
                        print(('selectedObjSeg', selectedObjSeg))
                        
                        
                    for iobj,objective in enumerate(selectedObjSeg):
                        selectedEdgeTimes={}
                        #cost_m = (selected[1][0] +G[selected[0]][successor]['c'][0], selected[1][1] +G[selected[0]][successor]['c'][1])
                        
                        cost_m=(selected[1][0]+objective[0],selected[1][1]+objective[1])#objective[:2]
                        for e in edgeTimes:
                            selectedEdgeTimes[e]=[edgeTimes[e][iobj]]                        
                        if verbose==True:
                            print('g_m', cost_m)
                        if successor not in SG:
                            for cost_sol in Costs:
                                if domination(cost_sol,F(cost_m,H[successor]),preference)==True:
                                    if verbose==True:
                                        print('b1')
                                    break
                            else:
                                Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
                                if verbose==True:
                                    print(successor, 'added to Open1', cost_m)
                                SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                if verbose==True:
                                    print('SG', SG.edges(data=True))
                                if successor in G_open:
                                    G_open[successor].append(cost_m)
                                else:
                                    G_open[successor]=[cost_m]
        #                        G_closed[successor]=[]
            #                print 'b2'
            #                break
            #            elif successor in G_open and successor in G_closed:
            #                print 'successor in G_open and successor in G_closed'
                        else:
                            grouped = []
                            if successor in G_open: 
            #                    print G_open[successor], G_open
                                grouped = grouped+G_open[successor]
                                if cost_m in G_open[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #                    print 'b3'
            #                    break
                            if successor in G_closed:
                                grouped = grouped+G_closed[successor]
                                if cost_m in G_closed[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #            elif successor in G_open:
            #                if cost_m in G_open[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)
            #            elif successor in G_closed:
            #                if cost_m in G_closed[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)  
                        
                            for vector in grouped:
                                if domination(vector,cost_m,preference)==True:
                                    if verbose==True:
                                        print('b4')
                                    break
                            else:
                                if successor in G_open:
                                    for vector1 in G_open[successor]:
                                        if domination(cost_m,vector1,preference)==True:
                                            G_open[successor].remove(vector1)
                                            if verbose==True:
                                                print(successor,  'removed from G_open', vector1)
                                            if [successor,vector1,F(vector1,H[successor])] in [oo[:3] for oo in Open]:
                                                Open[:]=[oo for oo in Open if oo[:3] != [successor,vector1,F(vector1,H[successor])]]
                                                if verbose==True:
                                                    print(successor,  'removed from Open', vector1)
                                if successor in G_closed:
                                    for vector2 in G_closed[successor]:
                                        if domination(cost_m,vector2,preference)==True:
                                            G_closed[successor].remove(vector2)
                                            if verbose==True:
                                                print(successor,  'removed from G_closed',vector2)
                                            
                                for cost_sol in Costs:
                                    if domination(cost_sol,F(cost_m,H[successor]),preference)==True:
                                        if [successor,cost_m,F(cost_m,H[successor]),predNode] in [oo[:3] for oo in Open]:
                                            Open[:]=[oo for oo in Open if oo[:3] !=[successor,cost_m,F(cost_m,H[successor])]]
                                        if verbose==True:
                                            print('b5')
                                        break
                                else:
                                    Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
                                    if verbose==True:
                                        print(successor, 'added to Open2', cost_m)
                                    if successor in G_open:
                                        G_open[successor].append(cost_m)
                                    else:
                                        G_open[successor] = [cost_m]
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
            #                    print 'b6'
            #                    break
            else:
                continue
            continue
    #print 'G_open', G_open
    print('infeasibleSols', infeasibleSols)
    return SG,Costs,Goaln

def airportNamoa_sim2(G,H,aircraft,nodes,edges, turns,dbases,EdgeSuccessors,start_node,end_node,segmentsDict,multiCosts=1,preference=[0,0,0],evenSelection=False,pathEdges=[],verbose=False):
    """
    turns are implemented similar as in kqpptw, 2 edges form a turn
    """
    rwy_holding_edges = ['2', '5', '10', '14', '77', '81', '87', '99', '103', '107', '151', '158', '162', '229', '234', '248', '261', '265']#cgk
    turns_flat = []
    xnodes={n[0]:n for n in nodes}
    #print 'turns_flat', turns_flat
    def F(exact,H):
        result = []
        for i,x in enumerate(exact):
            result.append(x+H[i])
        return result

    def domination(self, other,preference=[1,1,1]):
        #if self[0]*preference[0]+self[1]*preference[1]<other[0]*preference[0]+other[1]*preference[1]:
            #return True
        #else:
            #return False
    #    if len(self) != len(other):
    #        raise NotImplementedError
    #    else:
        not_worse = True
        strictly_better = False
        #originally for x,y in zip(self, other):
        #removed for eficiency, only 2 objectives
        for x, y in ((self[0],other[0]),(self[1],other[1])):
            
    #            if m:
    #                if x > y:
    #                    not_worse = False
    #                elif y > x:
    #                    strictly_better = True
            #print x,y
            if x > y:
                not_worse = False
            elif y > x:
                strictly_better = True
        return not_worse and strictly_better  
    def global_f(buf2,preference):
        #print buf2
        global_front = []
        
        solutionsx = buf2
        #print 'solutionsx', len(solutionsx)
        for solution_y in solutionsx:
            y_is_dominated = False
        #    print solution_y
            for solution_x in solutionsx:
                if (domination(solution_x[2], solution_y[2],preference)== True):
                    y_is_dominated = True
                    #print "x dominates y = ", solution_x, solution_y
                    break
            if (y_is_dominated == False)  and (solution_y not in global_front):
                global_front.append(solution_y)
                #print solutionsy[solutionsx.index(solution_y)]
        #print "x dominates y = ",domination([3,2],[4,4])
    #    print " "
        #print "global_front", global_front
        return global_front
    if verbose==True:
        print(G.nodes(data=True))
        print(G.edges(data=True))

    SG=nx.DiGraph()
    SG.add_node(start_node)
    G_closed = {}
    G_open = {start_node:[(0,0)]}
    Open = [(start_node,(0,0),F((0,0),H[start_node]),None)]

    Goaln = []
    Costs = []
    infeasibleSols = 0
    #predecessor=None
    #current_edge=None

    while len(Open)>0:
        #path selection
        if verbose==True:
            print('Open', Open)
        non_dom = global_f(Open,preference)#pareto_front_np(Open)
        if len(non_dom)==1:
            selected = non_dom[0]
        else:
            selected = sorted(non_dom, key=lambda x: x[1][0])[0]
        Open[:] = [item for item in Open if item != selected]
        if selected[0] in G_closed:
            G_closed[selected[0]].append(selected[1])
        else:    
            G_closed[selected[0]]=[selected[1]]
        if verbose==True:
            
            print('deleting', selected[0], G_open, G_open[selected[0]], 'from G_open')
        if len(G_open[selected[0]])>1:
            #G_open[selected[0]][:] = [item for item in G_open[selected[0]] if item != selected[1]]
            G_open[selected[0]].remove(selected[1])
        else:
            del G_open[selected[0]]
        if verbose==True:
            print('selected, G_open, G_closed', selected, G_open, G_closed)
        
        #solution recording
        if selected[0]==end_node:
            Goaln.append(selected[0])
            Costs.append(selected[1])
            Openx = [x for x in Open]
            for soli,sol in enumerate(Open):
                #print soli,sol 
                if domination(selected[1],sol[2],preference)==True:
                    if verbose==True:
                        print(selected[1],' dominates ',sol[2], ',removed from Open')
                    Openx.remove(sol)
            Open = [x for x in Openx]
            continue
        else: #path expansion
            #generate segments from node
            
            #
            for successorNode in G.neighbors(selected[0]):
                predecessor=selected[3]
                if predecessor==successorNode: #no u-turn is allowed
                    continue
                current_edge = getEdge(selected[0],successorNode,edges)
                current_edge = [current_edge[0], selected[0],successorNode]+current_edge[3:]
                if current_edge[1]+'x'+current_edge[2]+'x'+str(predecessor) in segmentsDict:
                    segments,turns30=segmentsDict[current_edge[1]+'x'+current_edge[2]+'x'+str(predecessor)]
                    
                else:
                    
                    segments,turns30=expandSegments_sim(current_edge,nodes,edges,predecessor,EdgeSuccessors)
                #if segments!=segmentsx or turns30 !=turns30x:
                    #print 'qqq',current_edge, predecessor, segments, segmentsx
                #turns_flat.extend(turns30)
                #print 'expand', current_edge,predecessor

                if verbose==True:
                    print('G.neighbors(selected[0])', [s for s in G.neighbors(selected[0])])
                    print('successor_node', successorNode)
                    print('current_edge', current_edge)
                    print('predecessor', predecessor)
                    print('segments', segments)
                    
                for segment in segments:
                    if verbose==True:
                        #pass
                        print('segment',segment)
                    if len(segment)>1:
                        if segment[-1][1] not in segment[-2][1:3]:
                            successor = segment[-1][1]
                            predNode = segment[-1][2]
                        else:
                            successor = segment[-1][2]
                            predNode = segment[-1][1]
                    else:
                        successor = successorNode
                        predNode = selected[0]
                    
                    segmentLen = sum([float(e[4]) for e in segment])
                    if xnodes[segment[0][1]][6] == 'crossing' or xnodes[segment[0][1]][6] == 'taxiway':
                        #first edge is turn
                        segmentLen = segmentLen - float(segment[0][4])
                    if xnodes[segment[-1][2]][6] == 'crossing' or xnodes[segment[-1][2]][6] == 'taxiway':
                        #last edge is turn
                        segmentLen = segmentLen - float(segment[-1][4])
                        
                    
                    #print 'segmentLen', segmentLen,'current_edge', current_edge
                    acft_type=aircraft[1]
                    if int(aircraft[12])==3:
                        weight_category='heavy'
                    else:
                        weight_category='medium'
                    startTime=float(aircraft[4][1])
                    
                    #print 't', isTurn(turns,segment[0][0]), segment
                    if selected[0] == start_node and acft_type=='departure':
                        #breakaway if departure
                        initial_v = 0
                        segment_type = 1
                        end_v=5.14
                        dbase=dbases[weight_category]['breakaway']
                        try:
                            dbEntry=dbase[round(segmentLen)]
                        except KeyError:
                            try:
                                dbEntry=dbase[round(segmentLen+1)]
                            except KeyError:
                                dbEntry=[0,0,0,0,0,0,0,0,0,0]
                                segment_type=2
                                initial_v=5.14
                                print('Not_in_dbase_break', segmentLen, current_edge, segment)
                    elif segmentLen<=0:
                        #turn
                        initial_v=5.14
                        segment_type=2
                        end_v=5.14
                        dbEntry=[0,0,0,0,0,0,0,0,0,0]
                        segmentLen = sum([float(e[4]) for e in segment])
                        
                    elif successor == end_node or (segment[-1][0] in rwy_holding_edges or segment[-1][7] in rwy_holding_edges):
                        #last segment , holding
                        initial_v=5.14
                        segment_type=3
                        end_v=0  
                        dbase=dbases[weight_category]['hold']
                        try:
                            dbEntry=dbase[round(segmentLen)] 
                        except KeyError:
                            try:
                                dbEntry=dbase[round(segmentLen+1)]
                            except KeyError: 
                                try:
                                    dbEntry=dbase[round(segmentLen-1)]
                                except KeyError:
                                    dbEntry=[0,0,0,0,0,0,0,0,0,0]
                                    segment_type=2
                                    print('Not_in_dbase_hold', segmentLen, current_edge, segment)                        
                    else:
                        initial_v=5.14
                        segment_type=1
                        end_v=5.14  
                        dbase=dbases[weight_category]['straight']
                        try:
                            dbEntry=dbase[round(segmentLen)]
                        except KeyError:
                            try:
                                dbEntry=dbase[round(segmentLen+1)]
                            except KeyError:                            
                                segment_type=2
                                dbEntry=[0,0,0,0,0,0,0,0,0,0]
                                print('Not_in_dbase_straight', segmentLen, current_edge, segment)                        
                    if verbose==True:
                        pass
                        print('segment_info:', initial_v,end_v,segmentLen,segment_type, dbEntry)
                    objSeg,pop,extrapop,validSols,edgeTimes= calculateEdgeTimes_sim3(startTime+selected[1][0],[0,initial_v,end_v,segmentLen,segment_type,0],dbEntry,weight_category,segment,G,multiCosts,preference,evenSelection,pathEdges,xnodes)
                    if verbose==True:
                        print('successor m', successor)
                        print('objSeg', objSeg)
                        print('validSols', validSols)
                        print('edgeTimes', edgeTimes)
                    #remove solutions which violate time windows
                    
                    if validSols[0]==False:
                        print('validSols-False')
                        print('successor_node', successorNode)
                        print('current_edge', current_edge) 
                    #print 'pathEdgesx', pathEdges
                    #for e in segment:
                        #if e[0] not in pathEdges:
                            #break
                    #else:
                        #print 'segment', segment
                    infeasibleSols+=(len(validSols)-sum(validSols))
                    objSeg[:]=[obj for i,obj in enumerate(objSeg) if validSols[i]==True]
                    for e in edgeTimes:
                        edgeTimes[e][:]=[et for i,et in enumerate(edgeTimes[e]) if validSols[i]==True]
                    selectedObjSeg=objSeg[:multiCosts]
                    if verbose==True:
                        print(('selectedObjSeg', selectedObjSeg))
                        
                        
                    for iobj,objective in enumerate(selectedObjSeg):
                        selectedEdgeTimes={}
                        #cost_m = (selected[1][0] +G[selected[0]][successor]['c'][0], selected[1][1] +G[selected[0]][successor]['c'][1])
                        
                        cost_m=(selected[1][0]+objective[0],selected[1][1]+objective[1])#objective[:2]
                        for e in edgeTimes:
                            selectedEdgeTimes[e]=[edgeTimes[e][iobj]]                        
                        if verbose==True:
                            print('g_m', cost_m)
                        
                        if successor not in SG:
                            for cost_sol in Costs:
                                if domination(cost_sol,F(cost_m,H[successor]),preference)==True:
                                    if verbose==True:
                                        print('b1')
                                    break
                            else:
                                Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
                                if verbose==True:
                                    print(successor, 'added to Open1', cost_m)
                                SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                if verbose==True:
                                    print('SG', SG.edges(data=True))
                                if successor in G_open:
                                    G_open[successor].append(cost_m)
                                else:
                                    G_open[successor]=[cost_m]
        #                        G_closed[successor]=[]
            #                print 'b2'
            #                break
            #            elif successor in G_open and successor in G_closed:
            #                print 'successor in G_open and successor in G_closed'
                        else:
                            grouped = []
                            if successor in G_open: 
            #                    print G_open[successor], G_open
                                grouped = grouped+G_open[successor]
                                if cost_m in G_open[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #                    print 'b3'
            #                    break
                            if successor in G_closed:
                                grouped = grouped+G_closed[successor]
                                if cost_m in G_closed[successor]:
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
                                    
            #            elif successor in G_open:
            #                if cost_m in G_open[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)
            #            elif successor in G_closed:
            #                if cost_m in G_closed[successor]:
            #                    SG.add_edge(successor,selected[0],c=cost_m)  
                        
                            for vector in grouped:
                                if domination(vector,cost_m,preference)==True:
                                    if verbose==True:
                                        print('b4')
                                    break
                            else:
                                if successor in G_open:
                                    for vector1 in G_open[successor]:
                                        if domination(cost_m,vector1,preference)==True:
                                            G_open[successor].remove(vector1)
                                            if verbose==True:
                                                print(successor,  'removed from G_open', vector1)
                                            if [successor,vector1,F(vector1,H[successor])] in [oo[:3] for oo in Open]:
                                                Open[:]=[oo for oo in Open if oo[:3] != [successor,vector1,F(vector1,H[successor])]]
                                                if verbose==True:
                                                    print(successor,  'removed from Open', vector1)
                                if successor in G_closed:
                                    for vector2 in G_closed[successor]:
                                        if domination(cost_m,vector2,preference)==True:
                                            G_closed[successor].remove(vector2)
                                            if verbose==True:
                                                print(successor,  'removed from G_closed',vector2)
                                            
                                for cost_sol in Costs:
                                    if domination(cost_sol,F(cost_m,H[successor]),preference)==True:
                                        if [successor,cost_m,F(cost_m,H[successor]),predNode] in [oo[:3] for oo in Open]:
                                            Open[:]=[oo for oo in Open if oo[:3] !=[successor,cost_m,F(cost_m,H[successor])]]
                                        if verbose==True:
                                            print('b5')
                                        break
                                else:
                                    Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
                                    if verbose==True:
                                        print(successor, 'added to Open2', cost_m)
                                    if successor in G_open:
                                        G_open[successor].append(cost_m)
                                    else:
                                        G_open[successor] = [cost_m]
                                    if (successor,selected[0]) in [(e[0],e[1]) for e in SG.edges()]:
                                        SG[successor][selected[0]]['c'].append(cost_m)
                                        SG[successor][selected[0]]['obj'].append(objective) 
                                        SG[successor][selected[0]]['et'].append(selectedEdgeTimes)
                                    else:
                                        SG.add_edge(successor,selected[0],c=[cost_m],obj=[objective],et=[selectedEdgeTimes])
                                    if verbose==True:
                                        print('added to SG', successor,selected[0],cost_m)
            #                    print 'b6'
            #                    break
            else:
                continue
            continue
    #print 'G_open', G_open
    print('infeasibleSols', infeasibleSols)
    return SG,Costs,Goaln

def reconstruct_route(route, aircraft, dbases, nodes, edges, G, multiCosts, preference, evenSelection, rwy_holding_edges, pathEdges=[], verbose=False):
    
    print("="*80)
    print("RECONSTRUCT_ROUTE CALLED - AIRCRAFT", aircraft[0])
    print("="*80)
    # ============================================
    # 在函数开头加
    # ============================================
    print(f"\n[reconstruct_route] START")
    print(f"  Aircraft {aircraft[0]}: {aircraft[2]} → {aircraft[3]}")
    print(f"  Start time: {aircraft[4]}")
    print(f"  Route segments: {len(route)}")
    print(f"  MultiCosts: {multiCosts}")
    
    xnodes = {n[0]: n for n in nodes}
    xedges = {n[0]: n for n in edges}
    acft_type = aircraft[1]
    
    if int(aircraft[12]) == 3:
        weight_category = 'heavy'
    else:
        weight_category = 'medium'
    
    startTime = float(aircraft[4][1])
    infeasibleSols = 0
    route_obj = [0, 0]
    new_route = []
    
    # ============================================
    # 在主循环中加详细debug
    # ============================================
    for seg_index, seg in enumerate(route):
        print(f"\n  [Segment {seg_index + 1}/{len(route)}]")
        
        new_route.append(seg)
        segment = []
        s = [xedges[e] for e in seg[2]['et']]
        s.sort(key=lambda x: seg[2]['et'][x[0]][0][0])
        
        for edge_index, e in enumerate(s):
            if edge_index == 0:
                if e[1] == seg[1]:
                    edge = [e[0], e[1], e[2]] + e[3:]
                else:
                    edge = [e[0], e[2], e[1]] + e[3:]
            else:
                if e[1] in s[edge_index - 1][1:3]:
                    edge = [e[0], e[1], e[2]] + e[3:]
                else:
                    edge = [e[0], e[2], e[1]] + e[3:]
            segment.append(edge)
        
        segment.sort(key=lambda x: seg[2]['et'][x[0]][0][0])
        
        segmentLen = sum([float(e[4]) for e in segment])
        
        print(f"    Segment length: {segmentLen:.2f}")
        print(f"    Edges in segment: {len(segment)}")
        
        # ... (segment_type判断的代码保持不变) ...
        
        if seg_index == 0 and acft_type == 'departure':
            initial_v = 0
            segment_type = 1
            end_v = 5.14
            dbase = dbases[weight_category]['breakaway']
            try:
                dbEntry = dbase[round(segmentLen)]
            except KeyError:
                try:
                    dbEntry = dbase[round(segmentLen + 1)]
                except KeyError:
                    dbEntry = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                    segment_type = 2
                    initial_v = 5.14
                    print('Not_in_dbase_break', segmentLen, segment)
        elif segmentLen <= 0:
            initial_v = 5.14
            segment_type = 2
            end_v = 5.14
            dbEntry = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            segmentLen = sum([float(e[4]) for e in segment])
        elif seg_index == (len(route) - 1) or (segment[-1][0] in rwy_holding_edges or segment[-1][7] in rwy_holding_edges):
            initial_v = 5.14
            segment_type = 3
            end_v = 0
            dbase = dbases[weight_category]['hold']
            try:
                dbEntry = dbase[round(segmentLen)]
            except KeyError:
                try:
                    dbEntry = dbase[round(segmentLen + 1)]
                except KeyError:
                    try:
                        dbEntry = dbase[round(segmentLen - 1)]
                    except KeyError:
                        dbEntry = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                        segment_type = 2
                        print('Not_in_dbase_hold', segmentLen, segment)
        else:
            initial_v = 5.14
            segment_type = 1
            end_v = 5.14
            dbase = dbases[weight_category]['straight']
            try:
                dbEntry = dbase[round(segmentLen)]
            except KeyError:
                try:
                    dbEntry = dbase[round(segmentLen + 1)]
                except KeyError:
                    segment_type = 2
                    dbEntry = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                    print('Not_in_dbase_straight', segmentLen, segment)
        
        print(f"    Segment type: {segment_type}, initial_v={initial_v}, end_v={end_v}")
        print(f"    Current start time: {startTime}")
        
        if verbose == True:
            print('segment_info:', initial_v, end_v, segmentLen, segment_type, dbEntry)
        
        # ============================================
        # 关键：调用calculateEdgeTimes前后加debug
        # ============================================
        print(f"    [DEBUG] Calling calculateEdgeTimes_sim_constant...")
        
        objSeg, pop, extrapop, validSols, edgeTimes = calculateEdgeTimes_sim_constant(
            startTime, [0, initial_v, end_v, segmentLen, segment_type, 0],
            dbEntry, weight_category, segment, G, multiCosts, preference,
            evenSelection, pathEdges, xnodes
        )
        
        print(f"    [DEBUG] calculateEdgeTimes returned:")
        print(f"      objSeg length: {len(objSeg)}")
        print(f"      validSols: {validSols}")
        print(f"      validSols count: {sum(validSols)}/{len(validSols)}")
        
        if verbose == True:
            print('objSeg', objSeg)
            print('validSols', validSols)
            print('edgeTimes', edgeTimes)
        
        # ============================================
        # 关键检查点
        # ============================================
        if validSols[0] == False:
            print(f'    [WARNING] validSols[0] is False for seg: {seg}')
        
        infeasibleSols += (len(validSols) - sum(validSols))
        
        print(f"    [DEBUG] Before filtering:")
        print(f"      objSeg length: {len(objSeg)}")
        
        # 过滤无效解
        objSeg[:] = [obj for i, obj in enumerate(objSeg) if validSols[i] == True]
        
        for e in edgeTimes:
            edgeTimes[e][:] = [et for i, et in enumerate(edgeTimes[e]) if validSols[i] == True]
        
        print(f"    [DEBUG] After filtering:")
        print(f"      objSeg length: {len(objSeg)}")
        
        selectedObjSeg = objSeg[:multiCosts]
        
        print(f"    [DEBUG] selectedObjSeg length: {len(selectedObjSeg)}")
        
        # ============================================
        # 关键：如果为空，详细诊断
        # ============================================
        if len(selectedObjSeg) == 0:
            print(f"\n    [CRITICAL] selectedObjSeg is EMPTY at segment {seg_index + 1}!")
            print(f"      Segment: {seg}")
            print(f"      Segment edges: {[e[0] for e in segment]}")
            print(f"      Segment type: {segment_type}")
            print(f"      Start time: {startTime}")
            print(f"      validSols was: {validSols}")
            print(f"      All solutions were INVALID (time window violations)")
            print(f"      Infeasible solutions so far: {infeasibleSols}")
            print(f"\n    [RETURN] Empty route")
            return [], []
        
        # 正常情况继续
        print(f"    [SUCCESS] Selected solution: {selectedObjSeg[0]}")
        
        startTime += selectedObjSeg[0][0]
        route_obj[0] += selectedObjSeg[0][0]
        route_obj[1] += selectedObjSeg[0][1]
        new_route[-1][2]['obj'] = selectedObjSeg[0]
        new_route[-1][2]['c'] = [x for x in route_obj]
        new_route[-1][2]['et'] = edgeTimes
    
    print(f"\n[reconstruct_route] SUCCESS")
    print(f"  Total route_obj: {route_obj}")
    print(f"  Segments: {len(new_route)}")
    
    return route_obj, new_route

def sumSubstract(x,y):
    return sum([abs(x[i]-y[i]) for i in range(min(len(x),len(y)))])
def listSubstract(x,y):
    return [x[i]-y[i] for i in range(min(len(x),len(y)))]
def inCost(x,y):
    isIn=False
    for yy in y:
        #print 's',sumSubstract(x,yy), x,y, abs(sumSubstract(x,yy))
        if abs(sumSubstract(x,yy))<0.1:
            isIn=True
            break
    return isIn

def Backtrack(SG, G,start_node, end_node, Costs):
    paths = []
    for cost in Costs:
        select_cost = cost
        node = end_node
        paths.append([end_node])
        while node != start_node:
            print('successors of ', node,[SG[node][successorx] for successorx in SG.neighbors(node)],select_cost)
            successor = [successorx for successorx in SG.neighbors(node) if inCost(select_cost,SG[node][successorx]['c'])][0]
        
            current_cost = select_cost
        
            select_cost = (current_cost[0] - G[successor][node]['c'][0], current_cost[1] - G[successor][node]['c'][1])
            node = successor
            paths[-1].append(node)
    return paths

def route(SG, start, end, output=[]):
    #print 'start', start, 'end', end
    if start==end:
        #print 'start==end'
        #print 'output', output
        return output
    else:
        #successors = [suc for suc in SG.edges() if suc not in ]
        for pred in input:
            #print 'pred', pred, start, end
            if pred[1]==end:
                predecessor=pred[0]
                output.append(predecessor)
                route(input,start,predecessor,output)
                #output.reverse()
            return output
    
def BacktrackSeg(SG, G,start_node, end_node, Costs, verbose=False):
    paths = []
    for cost in Costs:
        select_cost = cost
        if verbose:
            print('selecting cost', select_cost)
        node = end_node
        predNode=None
        paths.append([])
        while node != start_node:
            if predNode!= None:
                if verbose:
                    print('successors of ', node,[successorx for successorx in SG.neighbors(node)],[SG[node][successorx]['c'] for successorx in SG.neighbors(node)],[obj[:2] for obj in SG[predNode][node]['obj']],select_cost, 'predNode',predNode)
            successors=[]
            successorxx=None
            for successorx in SG.neighbors(node):
                for obj_i in range(len(SG[node][successorx]['c'])):
                    
                    #print 'x',obj_i, select_cost,SG[node][successorx]['c'][obj_i], (select_cost[0]-SG[node][successorx]['c'][obj_i][0]>=0) and (select_cost[1]-SG[node][successorx]['c'][obj_i][1]>=0)
                    if predNode==None:
                        if (select_cost[0]-SG[node][successorx]['c'][obj_i][0]>=0) and (select_cost[1]-SG[node][successorx]['c'][obj_i][1]>=0):
                            successors.append([successorx,obj_i])
                            successorxx=successorx
                    else:
                        #print 'x', listSubstract(select_cost,SG[node][successorx]['c'][obj_i]), inCost(listSubstract(select_cost,SG[node][successorx]['c'][obj_i]),[obj[:2] for obj in SG[predNode][node]['obj']]), [obj[:2] for obj in SG[predNode][node]['obj']]
                        if inCost(listSubstract(select_cost,SG[node][successorx]['c'][obj_i]),[obj[:2] for obj in SG[predNode][node]['obj']]):
                            successors.append([successorx,obj_i])
                            successorxx=successorx
                            #if len(SG.successors(node))==1:
                            break
            if len(successors)==0:
                print('len(successors)==0')
                break
            if verbose:
                print('successors', successors)
            for succ_i,successor in enumerate(successors):
                if verbose:
                    print('segment',succ_i, node, successor[0], SG[node][successor[0]], select_cost[0]-SG[node][successor[0]]['c'][successor[1]][0],select_cost[1]-SG[node][successor[0]]['c'][successor[1]][1])
                #for e in SG[node][successor]['et']:
                        #edgeTimes[e][:]=[et for i,et in enumerate(edgeTimes[e]) if validSols[i]==True]
                #改之前： segment=[node, successor[0], {'et':SG[node][successor[0]]['et'][successor[1]],'c':SG[node][successor[0]]['c'][successor[1]],'obj':SG[node][successor[0]]['obj'][successor[1]]}]
                #改之后：
                segment=[node, successor[0], {
                    'et':SG[node][successor[0]]['et'][successor[1]],
                    'c':SG[node][successor[0]]['c'][successor[1]],
                    'obj':SG[node][successor[0]]['obj'][successor[1]],
                    'sr':SG[node][successor[0]]['sr'][successor[1]],
                    'seg':SG[node][successor[0]]['seg'][successor[1]],
                    'seg_type':SG[node][successor[0]]['seg_type'][successor[1]]  # ← 加这行
                }]
                if verbose:
                    print('seg', segment)
                select_cost=SG[node][successor[0]]['c'][successor[1]]
                #select_cost = (current_cost[0] - G[successor][node]['c'][0], current_cost[1] - G[successor][node]['c'][1])
                predNode=node
                node = successor[0]
                
                paths[-1].append(segment)
                break
    for path in paths:
        path.reverse()
    return paths

#def BacktrackSG(SG, G,start_node, end_node, Costs):
    #"""Backtracking by disasembling the search graph SG"""
    #paths = []

    #for cost in Costs:
        #select_cost = cost
        #print 'selecting cost', select_cost
        #node = end_node
        #predNode=None
        #predSeg=None
        #paths.append([])
        #while node <> start_node:
            #if predNode<> None:
                #print 'successors of ', node,[successorx for successorx in SG[node]],[SG[node][successorx]['c'] for successorx in SG[node]],[obj[:2] for obj in predSeg],select_cost, 'predNode',predNode
            #else:
                #print 'successors of ', node,[successorx for successorx in SG[node]],[SG[node][successorx]['c'] for successorx in SG[node]]
            #successors=[]
            
            #for successorx in SG.successors(node):
                #breaker=False
                #for obj_i in range(len(SG[node][successorx]['c'])):
                    
                    #print 'x',obj_i, select_cost,SG[node][successorx]['c'][obj_i], (select_cost[0]-SG[node][successorx]['c'][obj_i][0]>=0) and (select_cost[1]-SG[node][successorx]['c'][obj_i][1]>=0)
                    #if predNode==None:
                        #if (select_cost[0]-SG[node][successorx]['c'][obj_i][0]>=0) and (select_cost[1]-SG[node][successorx]['c'][obj_i][1]>=0):
                            #successors.append([successorx,obj_i])
                            #breaker=True
                            #break                            
                    #else:
                        #print 'x', listSubstract(select_cost,SG[node][successorx]['c'][obj_i]), 'select_cost', select_cost, SG[node][successorx]['c'][obj_i]
                        #if inCost(listSubstract(select_cost,SG[node][successorx]['c'][obj_i]),[obj[:2] for obj in predSeg]):
                            #successors.append([successorx,obj_i])
                            #breaker=True
                            

                            #break
                ##else:
                    ##continue
                #if breaker:
                    #break
                    
                            ##if len(SG.successors(node))==1:
                                ##break
            #if len(successors)==0:
                #print 'len(successors)==0'
                #break
            #print 'successors', successors
            #for succ_i,successor in enumerate(successors):
                #print 'segment',succ_i, node, successor[0], SG[node][successor[0]], select_cost[0]-SG[node][successor[0]]['c'][successor[1]][0],select_cost[1]-SG[node][successor[0]]['c'][successor[1]][1]
                ##for e in SG[node][successor]['et']:
                        ##edgeTimes[e][:]=[et for i,et in enumerate(edgeTimes[e]) if validSols[i]==True]
                #segment=[node, successor[0], {'et':SG[node][successor[0]]['et'][successor[1]],'c':SG[node][successor[0]]['c'][successor[1]],'obj':SG[node][successor[0]]['obj'][successor[1]]}]
                #print 'seg', segment
                #select_cost=SG[node][successor[0]]['c'][successor[1]]
                #predSeg=SG[node][successor[0]]['obj']
                ##select_cost = (current_cost[0] - G[successor][node]['c'][0], current_cost[1] - G[successor][node]['c'][1])
                #if len(SG[node][successor[0]]['c']) == 1:
                    #SG.remove_edge(node,successor[0])
                #else:
                    #SG[node][successor[0]]['c'].remove(SG[node][successor[0]]['c'][successor[1]])
                    #SG[node][successor[0]]['obj'].remove(SG[node][successor[0]]['obj'][successor[1]])
                    #SG[node][successor[0]]['et'].remove(SG[node][successor[0]]['et'][successor[1]])                
                #predNode=node
                #node = successor[0]
                
                
                
                #paths[-1].append(segment)
    #return paths
