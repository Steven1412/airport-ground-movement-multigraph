#15.9.2017
import csv
import networkx as nx
from gm_parse import gm_parser
from gm_parse import gm_parser2
from landmarks import turnParser

#from scheduling import namoa_scheduling
#from scheduling import buildEdgeSuccessors
import math
import cProfile
from heur import readDict
#from sets import Set
from landmarks import writeSegments
from landmarks_kqpptw import writeSegments_kqpptw
from conflicting_edges import readConflictingEdges
import time
from landmarks import expandSegments


from pareto_test import pareto_front_np
from landmarks_kqpptw import expandSegments_kqpptw
from mo_astar import BacktrackSeg
import sys

def getEdge(start_node,end_node,edges):
    e = None
    for edge in edges:
        if start_node in edge[1:3] and end_node in edge[1:3]:
            e = edge
            break
    return e

def writeDict(name,dictionary,app=False):
    if app==False:
        w = open(name,'w')
        w.write('1st row endNodes (runways, gates), 2nd row all nodes, from 3rd row {endNode:{node:objs_vector}}, number of objs:2\n')
    else:
        w=open(name,'a')
    keyList1=[key for key in dictionary]
    #print('keyList1',keyList1)
    keyList2=[]
    w.write('keylist1,')
    for key in dictionary:
        w.write(key+',')
    w.write('\n')

    for key in keyList1:
        keyList3=[key3 for key3 in dictionary[key]]
        #print('x',keyList2,keyList3)
        w.write('keylist2,'+key+',')
        for key2 in keyList3:
            w.write(key2+',')
        w.write('\n')
        for key2 in keyList3:
            #print('k', key,key2)
            for val in dictionary[key][key2]:
                w.write(str(val)+',')
        w.write('\n')
    
    w.close()
    #for key, val in dictionary.items():
        #print key, val
        #w.writerow([key]+[val[k] for k in val])
        
def readDict2(name):
    dictionary = {}
    for i,line in enumerate(open(name)):
        if i==0:
            continue
        elif 'keylist1' in line:
            for key in line.split(',')[1:-1]:
                dictionary[key]={}
                keys1=line.split(',')[1:-1]
                #print('keys1',keys1)
        elif 'keylist2' in line:
            for key in line.split(',')[1:-1]:
                
                key1=line.split(',')[1:2][0] 
                keys2=line.split(',')[2:-1]
                #print('keys2',keys2)
                for key2 in keys2:
                    dictionary[key1][key2]=[]

        else:
            vals = line.split(',')[:-1]
            
            keyId=i-3
            key2Id=0
            for j,val in enumerate(vals):
                dictionary[key1][keys2[key2Id]].append(float(val))
                if j%2==1:
                    key2Id+=1

    return dictionary
#9.8.2017
#for piec-wise linear speed profile stored in database
import math
import cProfile
def readDbase(filename):
    file=open(filename, "r")
    dbase={}
    
    for line in file:
        buf=line.split('\t')
        dbase[float(buf[0])]=[float(b) for b in buf[1:-1]]
        
    return dbase
#@profile
def calculateEdgeTimes(startTime,segment,dbEntry,weightClass,segmentEdges,G,multiCosts):
    #segment=[id_seg in_sp en_sp length type holding_time]
    verbose=False
    objectives = [0,0,0]
    objSeg = []
    edgeTimes = {e[0]:[] for e in segmentEdges}
    pop = []
    extrapop = []
    length=segment[3]
    solCount=int(len(dbEntry)/10)
    validSols=[True]*solCount
    
    #for n number of paralel edges with diff costs change here: solCount,n
    if multiCosts==-1:
        solRange=range(solCount-1,solCount)
    else:
        solRange=range(min([solCount,multiCosts]))
    for solCounter in solRange:
        tempObjSeg = []
        tempPop =[]
        tempExtraPop =[]
        if segment[4]==1 and segment[1]>0:
            #straigth segment and in database and initial speed > 0 (=5.14)
            tempObjSeg.append(dbEntry[solCounter]) #obj1
            tempObjSeg.append(dbEntry[solCount+solCounter]) #obj2
            tempObjSeg.append(dbEntry[2*solCount+solCounter]) #obj3
            tempPop.append(dbEntry[3*solCount+solCounter]) #a1
            tempPop.append(dbEntry[4*solCount+solCounter]) #d1
            tempPop.append(dbEntry[5*solCount+solCounter]) #d2
            tempPop.append(dbEntry[6*solCount+solCounter]) #d4
            
            tempExtraPop.append(dbEntry[7*solCount+solCounter]) #a1
            tempExtraPop.append(dbEntry[8*solCount+solCounter]) #d1
            tempExtraPop.append(dbEntry[9*solCount+solCounter]) #d2
            #tempExtraPop.append(dbEntry[10*solCount+solCounter]) #d4
        elif segment[4]==2:
            #turning segment has all pop, extrapop = 0
            turnFuel=0.0
            hc=0.0
            if weightClass=='light':
                turnFuel = 0.0240
                hc = 20.040162574676550
            elif weightClass=='medium':
                turnFuel = 0.1010
                hc = 9.36999999988024
            elif weightClass=='heavy':
                turnFuel = 0.2280
                hc = 1.400000147234979
            tempObjSeg.append(length/5.14); #obj1
            tempObjSeg.append((length/5.14)*2*turnFuel); #obj2
            tempObjSeg.append((length/5.14)*2*turnFuel*hc); #obj3
            tempPop.append(0.0); #a1
            tempPop.append(0.0); #d1
            tempPop.append(segment[3]); #d2
            tempPop.append(0.0); #d4
            
            tempExtraPop.append(0.0); #a1
            tempExtraPop.append(0.0); #d1
            tempExtraPop.append(0.0); #d2
            #tempExtraPop.append(0.0); #d4                
        elif segment[4]==1 and segment[1]==0:
            #straigth segment with initial speed = 0, breakaway
            tempObjSeg.append(dbEntry[solCounter]) #obj1
            tempObjSeg.append(dbEntry[solCount+solCounter]) #obj2
            tempObjSeg.append(dbEntry[2*solCount+solCounter]) #obj3
            tempPop.append(dbEntry[3*solCount+solCounter]) #a1
            tempPop.append(dbEntry[4*solCount+solCounter]) #d1
            tempPop.append(dbEntry[5*solCount+solCounter]) #d2
            tempPop.append(dbEntry[6*solCount+solCounter]) #d4

            tempExtraPop.append(dbEntry[7*solCount+solCounter]) #a1
            tempExtraPop.append(dbEntry[8*solCount+solCounter]) #d1
            tempExtraPop.append(dbEntry[9*solCount+solCounter]) #d2
            #tempExtraPop.append(dbEntry[10*solCount+solCounter]) #d4
        elif segment[4]==3:
            tempObjSeg.append(dbEntry[solCounter]) #obj1
            tempObjSeg.append(dbEntry[solCount+solCounter]) #obj2
            tempObjSeg.append(dbEntry[2*solCount+solCounter]) #obj3
            tempPop.append(dbEntry[3*solCount+solCounter]) #a1
            tempPop.append(dbEntry[4*solCount+solCounter]) #d1
            tempPop.append(dbEntry[5*solCount+solCounter]) #d2
            tempPop.append(dbEntry[6*solCount+solCounter]) #d4

            tempExtraPop.append(dbEntry[7*solCount+solCounter]) #a1
            tempExtraPop.append(dbEntry[8*solCount+solCounter]) #d1
            tempExtraPop.append(dbEntry[9*solCount+solCounter]) #d2
            #tempExtraPop.append(dbEntry[10*solCount+solCounter]) #d4
        else:
            tempObjSeg.append(length/5.14); #obj1
            tempObjSeg.append(0.0) #obj2
            tempObjSeg.append(0.0) #obj3
            tempPop.append(0.0) #a1
            tempPop.append(0.0) #d1
            tempPop.append(0.0) #d2
            tempPop.append(0.0) #d4

            tempExtraPop.append(0.0) #a1
            tempExtraPop.append(0.0) #d1
            tempExtraPop.append(0.0) #d2
            #tempExtraPop.append(0.0) #d4

        #tempObjSeg[:]=[round(o,1) for o in tempObjSeg]
        objSeg.append(tempObjSeg)
        pop.append(tempPop)
        extrapop.append(tempExtraPop)

    
    return objSeg,pop,extrapop, validSols, edgeTimes

def calculateTurnFuel(length,weightClass):
    turnFuel=0.0
    hc=0.0
    if weightClass=='light':
        turnFuel = 0.0240
        hc = 20.040162574676550
    elif weightClass=='medium':
        turnFuel = 0.1010
        hc = 9.36999999988024
    elif weightClass=='heavy':
        turnFuel = 0.2280
        hc = 1.400000147234979
    return (length/15.43,(length/15.43)*2*turnFuel,(length/15.43)*2*turnFuel*hc)


def kqpptw_comp_scheduling(aircrafts,multiCosts=1,costsOnly=False):
    """
    Namoa routing and scheduling algorithm for comparison with k-QPPTW. 
    Implements turn segment creation (>30 deg) according to k-QPPTW in landmarks.py and mo_astar.py
    """
    ##initialisation**************************************
    print('This is kqpptw_comp_scheduling. multiCosts=',multiCosts)
    stime=time.time()
    
    #angles, nodes, edges = gm_parser('../results/data/hkg_network_post.txt','../results/data/hkg_angles.txt')

    #print 'aircrafts', aircrafts
    #turns=turnParser('../results/data/hkg_turns.txt')
    ##dbase= readDbase('../results/data/dbase_hkg_medium.txt')
    #dbases={'medium':{'straight':readDbase('../results/data/dbase_pek_medium.txt'),'breakaway':readDbase('../results/data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('../results/data/dbase_hkg_hold_medium.txt')}}
    #dbases['heavy']={'straight':readDbase('../results/data/dbase_pek_heavy.txt'),'breakaway':readDbase('../results/data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('../results/data/dbase_hkg_hold_heavy.txt')}
    #edges2=[e for e in edges if e[5]<>'runway']
    #edgeSuccessors=buildEdgeSuccessors(edges2)
    #turns_flat = Set([val for turn in turns for val in turn[0]])
    #segmentDict=writeSegments_kqpptw(nodes,edges2,turns_flat,edgeSuccessors)
    #conflictingEdges=readConflictingEdges('hkg_conflicting_edges_post.txt')
    #heurDict=readDict('heur.csv')
    angles, nodes, edges = gm_parser('.../results/data/pek5.txt','.../results/data/PEK5_angles.txt')

    #print 'aircrafts', aircrafts
    #aircrafts=[a for a in aircrafts if a[0]=='254']
    
    dbases={'medium':{'straight':readDbase('.../results/data/dbase_pek_medium.txt'),'breakaway':readDbase('.../results/data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('.../results/data/dbase_pek_hold_medium.txt')}}
    dbases['heavy']={'straight':readDbase('.../results/data/dbase_pek_heavy.txt'),'breakaway':readDbase('.../results/data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('.../results/data/dbase_pek_hold_heavy.txt')}
    edges2=[e for e in edges if e[5]!='runway']
    edgeSuccessors=buildEdgeSuccessors(edges2)
    #turns_flat = Set([val for turn in turns for val in turn[0]])
    segmentDict=writeSegments_kqpptw(nodes,edges2,[],edgeSuccessors)
    conflictingEdges=readConflictingEdges('.../results/data/pek5_conflicting_edges.txt')   
    #read heuristics from file;
    heurDict=readDict('.../results/data/heur_pek.csv')
    #angles, nodes, edges = gm_parser('.../results/data/doh.txt','.../results/data/PEK5_angles.txt')
    #dbases={'medium':{'straight':readDbase('.../results/data/dbase_doh_medium.txt'),'breakaway':readDbase('.../results/data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('.../results/data/dbase_doh_hold_medium.txt')}}
    #dbases['heavy']={'straight':readDbase('.../results/data/dbase_doh_heavy.txt'),'breakaway':readDbase('.../results/data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('.../results/data/dbase_doh_hold_heavy.txt')}
    #edges2=[e for e in edges if e[5]<>'runway']
    #edgeSuccessors=buildEdgeSuccessors(edges2)
    ##turns_flat = Set([val for turn in turns for val in turn[0]])
    #segmentDict=writeSegments_kqpptw(nodes,edges2,[],edgeSuccessors)
    #conflictingEdges=readConflictingEdges('.../results/data/doh_conflicting_edges.txt')   
    ##read heuristics from file;
    #heurDict=readDict('.../results/data/heur_doh.csv')
    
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
            #for testing
            if edge[0]=='2058':
                
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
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
        #H={}
        #for node in nodes:
            #length=nx.shortest_path_length(G,source=node,target=endNode,weight='length')
            
            #H[node[0]]=(0,0)
            #H[node]=(calculateTurnFuel(length,'medium')[0],calculateTurnFuel(length,'medium')[1])
            #print 'len', H[node]
        print('Scheduling aircraft',aircraft[1], 'id', aircraft[0],'startNode', startNode, 'endNode',endNode)
        stime=time.time()
        
        #SG,Costs,Goaln = Namoa(G,H,'2448','1247',verbose=False)
        #SG,Costs,Goaln = airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,verbose=False)
        cProfile.runctx('airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,verbose=False)',{'airportNamoa_kqpptw':airportNamoa_kqpptw,'G':G,'H':H,'aircraft':aircraft,'nodes':nodes,'edges':edges,'dbases':dbases,'edgeSuccessors':edgeSuccessors,'startNode':startNode,'endNode':endNode,'segmentDict':segmentDict,'multiCosts':multiCosts},{})

        #print 'Goaln', Goaln
        #plot_SG(nodes, edges,SG)
        if len(Costs)==0:
            print('No path found! Extending.')
            for extension in range(1,11):
                print('extending by', extension*60, 's')
                aircraft[4]=[int(aircraft[4][0])+extension*60]*3
                SG,Costs,Goaln = airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,verbose=False)
                if len(Costs)>0:
                    break
            else:
                print('No path found! Quitting.')
                break
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        #print 'final SG', SG.edges(data=True)
        print('COSTS', len(Costs), Costs)            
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
def airportNamoa_kqpptw_single(G,H,aircraft,nodes,edges, turns,dbases,EdgeSuccessors,start_node,end_node,segmentsDict,multiCosts=1,verbose=False):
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

    def domination(self, other,multiCosts):
    #    if len(self) != len(other):
    #        raise NotImplementedError
    #    else:
        not_worse = True
        strictly_better = False
        #originally for x,y in zip(self, other):
        #only single obj for single obj search
        if multiCosts==-1:
            x=self[1]
            y=other[1]
        else:
            x=self[0]
            y=other[0]            

        if x > y:
            not_worse = False
        elif y > x:
            strictly_better = True
        return not_worse and strictly_better  
    def global_f(buf2,multiCosts):
        #print buf2
        global_front = []
        
        solutionsx = buf2
        #print 'solutionsx', len(solutionsx)
        for solution_y in solutionsx:
            y_is_dominated = False
        #    print solution_y
            for solution_x in solutionsx:
                if (domination(solution_x[2], solution_y[2],multiCosts)== True):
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
    #predecessor=None
    #current_edge=None

    while len(Open)>0:
        #path selection
        if verbose==True:
            print('Open', Open)
        non_dom = global_f(Open,multiCosts)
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
                if domination(selected[1],sol[2],multiCosts)==True:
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
                    
                    segments,turns30=expandSegments_kqpptw(current_edge,nodes,edges,predecessor,EdgeSuccessors)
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
                    elif successor == end_node:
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
                    objSeg,pop,extrapop,validSols,edgeTimes= calculateEdgeTimes(startTime+selected[1][0],[0,initial_v,end_v,segmentLen,segment_type,0],dbEntry,weight_category,segment,G,multiCosts)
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
                                if domination(cost_sol,F(cost_m,H[successor]),multiCosts)==True:
                                    if verbose==True:
                                        print('b1')
                                    break
                            else:
                                Open.append([successor,cost_m,F(cost_m,H[successor]),predNode])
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
                                if domination(vector,cost_m,multiCosts)==True:
                                    if verbose==True:
                                        print('b4')
                                    break
                            else:
                                if successor in G_open:
                                    for vector1 in G_open[successor]:
                                        if domination(cost_m,vector1,multiCosts)==True:
                                            G_open[successor].remove(vector1)
                                            if verbose==True:
                                                print(successor,  'removed from G_open', vector1)
                                            if [successor,vector1,F(vector1,H[successor])] in [oo[:3] for oo in Open]:
                                                Open[:]=[oo for oo in Open if oo[:3] != [successor,vector1,F(vector1,H[successor])]]
                                                if verbose==True:
                                                    print(successor,  'removed from Open', vector1)
                                if successor in G_closed:
                                    for vector2 in G_closed[successor]:
                                        if domination(cost_m,vector2,multiCosts)==True:
                                            G_closed[successor].remove(vector2)
                                            if verbose==True:
                                                print(successor,  'removed from G_closed',vector2)
                                            
                                for cost_sol in Costs:
                                    if domination(cost_sol,F(cost_m,H[successor]),multiCosts)==True:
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

def kqpptw_comp_scheduling_single(nodes, edges,aircrafts,dbases,heurDict,multiCosts=1,costsOnly=False):
    """
    Namoa routing and scheduling algorithm for comparison with k-QPPTW. 
    Implements turn segment creation (>30 deg) according to k-QPPTW in landmarks.py and mo_astar.py
    """
    ##initialisation**************************************
    print('This is kqpptw_comp_scheduling. multiCosts=',multiCosts)
    stime=time.time()
    
    #angles, nodes, edges = gm_parser('../results/data/hkg_network_post.txt','../results/data/hkg_angles.txt')

    #print 'aircrafts', aircrafts
    #turns=turnParser('../results/data/hkg_turns.txt')
    ##dbase= readDbase('../results/data/dbase_hkg_medium.txt')

    #edges2=[e for e in edges if e[5]<>'runway']
    #edgeSuccessors=buildEdgeSuccessors(edges2)
    #turns_flat = Set([val for turn in turns for val in turn[0]])
    #segmentDict=writeSegments_kqpptw(nodes,edges2,turns_flat,edgeSuccessors)
    #conflictingEdges=readConflictingEdges('hkg_conflicting_edges_post.txt')
    #heurDict=readDict('heur.csv')
    #angles, nodes, edges = gm_parser('../results/data/pek5.txt','../results/data/PEK5_angles.txt')

    #print 'aircrafts', aircrafts
    #aircrafts=[a for a in aircrafts if a[0]=='254']
    

    edges2=[e for e in edges if e[5]!='runway']
    edgeSuccessors=buildEdgeSuccessors(edges2)
    #turns_flat = Set([val for turn in turns for val in turn[0]])
    segmentDict=writeSegments_kqpptw(nodes,edges2,[],edgeSuccessors)
      
    #read heuristics from file;
    
    #angles, nodes, edges = gm_parser('../results/data/doh.txt','../results/data/PEK5_angles.txt')
    #dbases={'medium':{'straight':readDbase('../results/data/dbase_doh_medium.txt'),'breakaway':readDbase('../results/data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('../results/data/dbase_doh_hold_medium.txt')}}
    #dbases['heavy']={'straight':readDbase('../results/data/dbase_doh_heavy.txt'),'breakaway':readDbase('../results/data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('../results/data/dbase_doh_hold_heavy.txt')}
    #edges2=[e for e in edges if e[5]<>'runway']
    #edgeSuccessors=buildEdgeSuccessors(edges2)
    ##turns_flat = Set([val for turn in turns for val in turn[0]])
    #segmentDict=writeSegments_kqpptw(nodes,edges2,[],edgeSuccessors)
    #conflictingEdges=readConflictingEdges('../results/data/doh_conflicting_edges.txt')   
    ##read heuristics from file;
    #heurDict=readDict('../results/data/heur_doh.csv')
    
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
            #for testing
            if edge[0]=='2058':
                
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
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
    Hx={}
    for aircraft in aircrafts[:]:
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
        SG,Costs,Goaln = airportNamoa_kqpptw_single(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,verbose=False)
        #cProfile.runctx('airportNamoa_kqpptw_single(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,multiCosts,verbose=False)',{'airportNamoa_kqpptw_single':airportNamoa_kqpptw_single,'G':G,'H':H,'aircraft':aircraft,'nodes':nodes,'edges':edges,'dbases':dbases,'edgeSuccessors':edgeSuccessors,'startNode':startNode,'endNode':endNode,'segmentDict':segmentDict,'multiCosts':multiCosts},{})

        #print 'Goaln', Goaln
        #plot_SG(nodes, edges,SG)
        if len(Costs)==0:
            print('No path found! Extending.')
            for extension in range(1,11):
                print('extending by', extension*60, 's')
                aircraft[4]=[int(aircraft[4][0])+extension*60]*3
                SG,Costs,Goaln = airportNamoa_kqpptw(G,H,aircraft,nodes,edges, [],dbases,edgeSuccessors,startNode,endNode,segmentDict,verbose=False)
                if len(Costs)>0:
                    break
            else:
                print('No path found! Quitting.')
                break
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        #print 'final SG', SG.edges(data=True)
        print('COSTS', len(Costs), Costs)            
        if costsOnly==True:
            returnCosts.append(Costs)

        
        paths= BacktrackSeg(SG, G,startNode,endNode, Costs,verbose=False)
        if endNode not in Hx:
            Hx[endNode]={}
        if multiCosts==-1:
            mincost=min([c[1] for c in Costs])
            mincost_index=[c[1] for c in Costs].index(mincost)
        else:
            mincost=min([c[0] for c in Costs])
            mincost_index=[c[0] for c in Costs].index(mincost)            
        selectedPath=paths[mincost_index]
        currentNode=startNode
        if currentNode in Hx[endNode]:
            existingValue=Hx[endNode][currentNode]
        else:
            existingValue=(float('inf'),float('inf'))
        print('existingValue',existingValue,endNode,currentNode)
        if multiCosts==-1:
            if existingValue[1]>mincost:
                Hx[endNode][currentNode]=(0,mincost)
        else:
            if existingValue[0]>mincost:
                Hx[endNode][currentNode]=(mincost,0)
        print('endNode,currentNode',endNode,currentNode,mincost)
        for segment in selectedPath:
            if segment[0]==currentNode:
                currentNode=segment[1]
            else:
                currentNode=segment[0]
            if currentNode in Hx[endNode]:
                existingValue=Hx[endNode][currentNode]
            else:
                existingValue=(float('inf'),float('inf')) 
            if multiCosts==-1:
                cost=mincost-segment[2]['c'][1]
            else:
                cost=mincost-segment[2]['c'][0]
            if multiCosts==-1:
                if existingValue[1]>cost:
                    Hx[endNode][currentNode]=(0,cost)
            else:
                if existingValue[0]>cost:
                    Hx[endNode][currentNode]=(cost,0)
            print('endNodex,currentNode',endNode,currentNode,cost)
        etime=time.time()
        print('elapsed time (s):', etime-stime)
        runTimes.append(etime-stime)
        print('Hx', len(Hx[endNode]))
        
    return Hx

def write(name,nodes,edges,aircrafts,multiCosts,dbases,heurDict):
    def isTurn(turns,edge_id):
        if str(edge_id) in turns:
            return True
        else:
            return False
    
        return rturn
    def get_successor(edge,edges):
        return [e for e in edges if (edge[1] in e[1:3] or edge[2] in e[1:3]) and e[0]!=edge[0]]


    def angle(x1,y1,x2,y2,x3,y3):
    ##    print x1,y1,x2,y2,x3,y3
        angle = 0.0
        x1 = float(x1)
        x2 = float(x2)
        y1 = float(y1)
        y2 = float(y2)
        x3 = float(x3)
        y3 = float(y3)
        x12 = (x1 - x2)**2
        y12 =(y1 - y2)**2
        length12 = math.sqrt(x12+y12)

        x23 = (x2 - x3)**2
        y23 = (y2 - y3)**2
        length23 = math.sqrt(x23+y23)

        x13 = (x1 - x3)**2
        y13 = (y1 - y3)**2

        length13 = math.sqrt(x13+y13)

        term = (length13*length13 - length12*length12 - length23*length23) / (-2.0 * length12 * length23)

        if (term < -1):
            term = -1


        if (term > 1):
            term = 1

        angle = math.pi - math.acos(term);

        return math.degrees(angle)
    def get_angle(x,y):

        edge1 = get_edge(x)
        edge2 = get_edge(y)
        #print 'edge', edge1, edge2
        if xnodes[edge1[1]] != xnodes[edge2[1]] and xnodes[edge1[1]] != xnodes[edge2[2]]:
            node1 = xnodes[edge1[1]]
            node2 = xnodes[edge1[2]]
        else:
            node1 = xnodes[edge1[2]]
            node2 = xnodes[edge1[1]]

        node3 = xnodes[edge2[1]]
        if node3 == node1 or node3 == node2:
            node3 = xnodes[edge2[2]]
        #print node1, node2, node3
        return angle(node1[1],node1[2],node2[1],node2[2],node3[1],node3[2])
    def get_edge(x):
        for edge in edges:
            if (edge[0] == x):
                return edge    
    def successor(edge,edgeSuccessors, examined=[]):
        '''returns adjaccent edges to argument edge which are not in examined list'''
        successors = []
        #print 'ex',edge,edgeSuccessors[edge[0]]
        #for edge2 in edgeSuccessors[edge[0]]:
        #for edge2 in edges:
            #if edge == edge2:
                #continue
            #if edge[2] in edge2[1:3]:
                #if edge2[0] not in examined:
    ##                print 'succ', edge, edge2
                    #if edge[2]==edge2[1]:
                        #successors.append([edge2[0], edge2[1], edge2[2], edge2[3], edge2[4], edge2[5]])
                    #else:
                        #successors.append([edge2[0], edge2[2], edge2[1], edge2[3], edge2[4], edge2[5]])
        successors2=[]
        for edge2 in edgeSuccessors[edge[0]]:
        
            if edge == edge2:
                continue
            if edge[2] in edge2[1:3] or edge[1] in edge2[1:3]:
                if edge2[0] not in examined:
    #                print 'succ', edge, edge2
                    if edge[2]==edge2[1]:
                        successors2.append([edge2[0], edge2[1], edge2[2], edge2[3], edge2[4], edge2[5]])
                    else:
                        successors2.append([edge2[0], edge2[2], edge2[1], edge2[3], edge2[4], edge2[5]])
        #if successors<>successors2:
            #print 'exception', edge, successors, successors2
        return successors2    

    xnodes={}
    for node in nodes:
        xnodes[node[0]] = node

    edges2=[e for e in edges if e[5]!='runway']
    edgeSuccessors=buildEdgeSuccessors(edges2)
    xedges={}
    for edge in edges:
        xedges[edge[0]] = edge
    #construct NX graph
    G=nx.DiGraph()
    for edge in edges:
        if edge[5] != 'runway':
            if edge[0]=='1921':
                
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
            else:
                G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
                
    

    
    #exitNodes = [n[0] for n in nodes if (n[6]=='gate' or n[6]=='runway') and n[0] in G.nodes()]
    #exitNodes=['1247','381','1982','1966','1936','1993','1536','110','492','2006','1983']
    #exitNodes=['381'] #for aircraft id 56
    exitNodes=[]
    for aircraft in aircrafts[:]:

        if aircraft[3] not in exitNodes:
            exitNodes.append(aircraft[3])            
    H={endNode:{} for endNode in exitNodes}
    print('exitNodes',len(exitNodes))
    startNodes=[]
    for a in aircrafts:
        if a[2] not in startNodes:
            startNodes.append(a[2])
    for i,edge in enumerate(edges):
        segments=[]
        if edge[5]=='runway':
            continue
        #print i, 'of', len(edges), len(segments), edge
        if edge[5] =='gate':
            if edge[1] not in startNodes:
                startNodes.append(edge[1])
            if edge[2] not in startNodes:
                startNodes.append(edge[2])
            continue
        for succ in successor(edge,edgeSuccessors, []):
            #print 'suc', succ,get_angle(edge[0],succ[0])
            if (get_angle(edge[0],succ[0]) > 30):
                #print 'succ', edge,succ
                if edge[1] not in startNodes:
                    startNodes.append(edge[1])
                if edge[2] not in startNodes:
                    startNodes.append(edge[2])
    print('startNodes', len(startNodes))
    aircrafts=[]
    counter=0
    
    for i,endNode in enumerate(exitNodes[:]):
        #if endNode not in G.nodes():
            #continue
        print('node', i, 'of', len(exitNodes))
        for node in startNodes:
            #length=nx.shortest_path_length(G,source=node,target=endNode[0],weight='length')
            counter+=1
            aircrafts.append([str(counter), 'arrival', node, endNode, [str(counter*1000)]*3, [str(counter*1000)]*3, '0', '1.0', '1.0', '1.0', '1', '1', '2', '1', ''])

            #H[node[0]]=(0,0)
            #H[endNode[0]][node]=(calculateTurnFuel(length,'medium')[0],calculateTurnFuel(length,'medium')[1])
    print('aircrafts', len(aircrafts), 'multiCosts=',multiCosts)
    
    Hx=kqpptw_comp_scheduling_single(nodes, edges,aircrafts[:],dbases,heurDict,multiCosts,costsOnly=False)
    print('costs', Hx)
    #for i,cost in enumerate(returnCosts):
        #if len(cost)==0:
            #continue
        #mincost1=min([c[0] for c in cost])
        #mincost2=min([c[1] for c in cost])
        #node=aircrafts[i][2]
        #endNode=aircrafts[i][3]
        #H[endNode][node]=(mincost1,mincost2)
        
    writeDict('heur_'+name+'_h2x'+str(multiCosts)+'.csv',Hx)
            
#print readDict('heur.csv')

def main(name,nodes,edges,aircrafts,multiCosts,dbases,heurDict):
    write(name,nodes,edges,aircrafts,multiCosts,dbases,heurDict)

if __name__ == "__main__":
    airportInstance=None
    if len(sys.argv) > 1:
        airportInstance = str(sys.argv[1])
    multiCosts=1
    if len(sys.argv) > 2:
        multiCosts = int(str(sys.argv[2]))
    if len(sys.argv) > 3:
        range1=int(str(sys.argv[3]))
        range2=int(str(sys.argv[4]))
    else:
        range1=None
        range2=None
    if airportInstance=="doh":
        
        _, nodes, edges = gm_parser('../results/data/doh.txt','../results/data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('../results/data/doh_all.acr','')#('hkg_17_jan_2017_11.acr','')
        dbases={'medium':{'straight':readDbase('../results/data/dbase_doh_medium.txt'),'breakaway':readDbase('../results/data/dbase_doh_breakaway_medium.txt'),'hold':readDbase('../results/data/dbase_doh_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('../results/data/dbase_doh_heavy.txt'),'breakaway':readDbase('../results/data/dbase_doh_breakaway_heavy.txt'),'hold':readDbase('../results/data/dbase_doh_hold_heavy.txt')} 
        heurDict=readDict('../results/data/heur_doh.csv')  
        name='doh'
    elif airportInstance=="hkg":
        _, nodes, edges = gm_parser('../results/data/hkg_network_post.txt','../results/data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('../results/data/hkg_17_jan_2017.acr','')#('hkg_17_jan_2017_11.acr','')
        dbases={'medium':{'straight':readDbase('../results/data/dbase_pek_medium.txt'),'breakaway':readDbase('../results/data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('../results/data/dbase_hkg2_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('../results/data/dbase_pek_heavy.txt'),'breakaway':readDbase('../results/data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('../results/data/dbase_hkg_hold_heavy.txt')} 
        heurDict=readDict('../results/data/heur_hkg.csv')
        name='hkg'
        
    elif airportInstance=="pek":
        _, nodes, edges = gm_parser('../results/data/pek5.txt','../results/data/PEK5_angles.txt')
        _, _, _, aircrafts = gm_parser2('../results/data/pek_all.acr','')#('hkg_17_jan_2017_11.acr','')  
        heurDict=readDict('../results/data/heur_pek.csv')
        dbases={'medium':{'straight':readDbase('../results/data/dbase_pek_medium.txt'),'breakaway':readDbase('../results/data/dbase_pek_breakaway_medium.txt'),'hold':readDbase('../results/data/dbase_pek_hold_medium.txt')}}
        dbases['heavy']={'straight':readDbase('../results/data/dbase_pek_heavy.txt'),'breakaway':readDbase('../results/data/dbase_pek_breakaway_heavy.txt'),'hold':readDbase('../results/data/dbase_pek_hold_heavy.txt')} 
        name='pek'
        if range1!=None:
            aircrafts[:]=aircrafts[range1:range2]
            aircrafts.sort(key=lambda x:int(x[4][0]))
            name='pek_'+str(range1)+'x'+str(range2)+'_'
        heurDict=readDict('../results/data/heur_pek.csv')        
    main(name,nodes,edges,aircrafts,multiCosts,dbases,heurDict)
