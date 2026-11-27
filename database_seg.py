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
# [database_seg] 段版专用副本: math.sqrt(abs1)->max(abs1,0)防负判别式崩溃(初速0 breakaway). 原版database.py不动(留给NAMOA*)。
def calculateEdgeTimes(startTime,segment,dbEntry,weightClass,segmentEdges,G,multiCosts,preference,evenSelection,pathEdges,holding_enabled):
    #segment=[id_seg in_sp en_sp length type holding_time]
    verbose=False
    objectives = [0,0,0]
    objSeg = []
    edgeTimes = {e[0]:[] for e in segmentEdges}
    pop = []
    extrapop = []
    length=segment[3]
    solCount=int(len(dbEntry)/10)
    validSols=[]

    #for n number of paralel edges with diff costs change here: solCount,n
    if segment[4]!=2: #turn
        if evenSelection==True:
            calculatedCosts=[dbEntry[solCounter]*(1)+dbEntry[solCount+solCounter]*(0) for solCounter in range(solCount)] #preference is 1,0 to evenly select wrt time
            calculatedCostsSorted =sorted(calculatedCosts)
            solRange=[calculatedCosts.index(calculatedCostsSorted[0])]

            calculatedCosts2=[dbEntry[solCounter] for solCounter in range(solCount)]
            calculatedCosts3=[dbEntry[solCount+solCounter] for solCounter in range(solCount)]
            minT = calculatedCosts2.index(min(calculatedCosts2))
            minF = calculatedCosts3.index(min(calculatedCosts3))
            if minT not in solRange:
                solRange.append(minT)
            if minF not in solRange:
                solRange.append(minF)
            costRange = max(calculatedCostsSorted)-min(calculatedCostsSorted)
            solIndexes=[]
            for solIndex,calculatedCost in enumerate(calculatedCostsSorted):
                if calculatedCost >= min(calculatedCostsSorted)+((costRange/float(max(2,multiCosts)-1))*(len(solIndexes)+1)):
                    solIndexes.append(solIndex)
            #solIndexes = [5,2,7,1,8,3,6,4]
            for solIndex in range(multiCosts-len(solRange)):
                if solIndex > len(solIndexes)-1:
                    break
                if calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]) not in solRange:
                    solRange.append(calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]))
            solRange=solRange[:multiCosts]
        else:
            calculatedCosts=[dbEntry[solCounter]*preference[0]+dbEntry[solCount+solCounter]*preference[1] for solCounter in range(solCount)]

            #print('calculatedCosts', calculatedCosts)
            calculatedCostsSorted =sorted(calculatedCosts)
            #print('calculatedCostsSorted', calculatedCostsSorted)
            solRange=[calculatedCosts.index(calculatedCostsSorted[i]) for i in range(multiCosts)]
            #print('solRange',solRange)
    else:
        solRange=[0]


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
        #reconstruct speed profile
        d4 = length - (tempPop[1] + tempPop[2] + tempExtraPop[0])
        d3 = tempExtraPop[0]
        d2 = tempPop[2]
        d1 = tempPop[1]
        initial_speed = segment[1]
        a1 = tempPop[0]
        a2 = tempExtraPop[1]

        a3 = 0.98
        if a1==0.0:
            t1=0.0
        else:
            t1 = (-2*initial_speed+math.sqrt(4*(initial_speed**2)+8*a1*d1))/(2*a1)
        #find out the highest speed when reaching the end of the first phase
        sp_f = initial_speed + a1*t1
        #t2
        t2 = d2 / sp_f
        #t3
        if a2==0.0 and d3 == 0.0:
            t3=0

        elif a2==0.0 and d3 != 0.0:

            cs = initial_speed + a1 * t1 + a2 * t2
            t3 = d3/cs

        else:

            # for calculate purpose
            abs1 = 4*(sp_f**2)-8*a2*d3
            if (abs(abs1) < 0.01):

                abs1 = 0.0



            t3 = (2*sp_f-math.sqrt(max(abs1,0.0)))/(2*a2)

        # t4
        sp_f4 = sp_f - a2 * t3

        if segment[4]==2:
            t4 = 0
        elif (a3 == 0.0 and d4 == 0.0):

            t4 = 0.0

        elif (a3 == 0.0 and d4 !=0.0):

            #//% speed from last phase
            ls = initial_speed + a1*t1 - a2*t3
            t4 = d4/ls

        elif segment[2]==0.0:
            #last segment, a/c will stop

            t4 = sp_f4/a3

        else:

            #//% for calculate purpose

            abs1 = 4*((sp_f4**2))-8*a3*d4
            if (abs(abs1) < 0.01):

                abs1 = 0.0


            t4 = (2*sp_f4-math.sqrt(max(abs1,0.0)))/(2*a3)

        #//% time
        t = t1 + t2 + t3 + t4
        
        # ← 加在这里，就在这一行下面 用来debug速度在hold不为零
        if segment[4]==3:
            print(f"HOLD DEBUG: d1={d1}, d2={d2}, d3={d3}, d4={d4}, length={length}, initial_speed={initial_speed}, segment[2]={segment[2]}")

        if verbose==True:
            print('t',t1,t2,t3,t4, t)
            print('dist', d1+d2+d3+d4)
        #

        #
        distance=[]
        #for t in range(int(t1*100)):
            #t=t/100.0
            #v=initial_speed+a1*t
            #s = initial_speed*t+0.5*a1*(t**2)
            #distance.append([s,t])
            ##print s, t, a1,v
        #if verbose==True:
            #print 'sd1',s,d1
        #v=initial_speed+a1*t1
        #s = initial_speed*t1+0.5*a1*(t1**2)
        #distance.append([s,t1])
        ##print 'd1', distance
        ##print t2
        #for t in range(int(t2*100)):
            #t=t/100.0
            #v=initial_speed+a1*t1
            #s=v*t
            #distance.append([d1+s,t+t1])
            ##print s,t
        #if verbose==True:
            #print 'sd2',s,d2
        #s = v*t2
        #distance.append([d1+s,t2+t1])
        ##print 'd2', distance
        ##print len(distance)

        #for t in range(int(t3*100)):
            #t=t/100.0
            #v=initial_speed+a1*t1
            #s = (initial_speed+ a1*t1)*t-0.5*a2*(t**2)
            #distance.append([d1+d2+s,t+t1+t2])

        #if verbose==True:
            #print 'sd3',s,d3

        #s = (initial_speed+ a1*t1)*t3-0.5*a2*(t3**2)
        #distance.append([d1+d2+s,t1+t2+t3])
        ##print 'd3', distance
        #for t in range(int(t4*100)):
            #t=t/100.0
            #v3=initial_speed+a1*t1-a2*t3
            #s=v3*t-0.5*a3*(t**2)
            #distance.append([d1+d2+d3+s,t+t1+t2+t3])

        #if verbose==True:
            #print 'sd4',s,d4, v3
        #v3=initial_speed+a1*t1-a2*t3
        #s=v3*t4-0.5*a3*(t4**2)
        #distance.append([d1+d2+d3+s,t2+t1+t3+t4])
        #for dd in distance:
            #print dd
        holding_timex=-1
        holding_times=[0]
        holding_time=0
        t_start=startTime
        #print 't_start', t_start
        t_end=startTime
        #print '1t_start,t_end', t_start, t_end
        validSols.append(True)
        while holding_timex<0 or validSols[-1]==False and holding_timex<300:
            holding_timex=max((holding_timex,0))
            holding_timex+= max(holding_times)
            #print segment
            #if holding_timex>0:
                #print 'x', 'holding_time', holding_timex, holding_times
            t_start=startTime+holding_timex
            #print 't_start', t_start
            t_end=startTime+holding_timex
            #print 't_start,t_end', t_start, t_end
            holding_times=[0]

            v_start_edge = initial_speed   # ← 加在 for edge_index 循环之前
            
            for edge_index,edge in enumerate(segmentEdges):
                d_start = sum([float(e[4]) for e in segmentEdges[0:edge_index]])
                d_end = sum([float(e[4]) for e in segmentEdges[0:edge_index+1]])
                #print 'distance', distance,d_end
                #
                #% check if the current edge is within the first phase (acceleration phase) of the segment
                if d_end<=d1:

                    #//% calculate the time needed for the current edges
                    if (a1==0):
                        t = 0.0
                    else:

                        t = (-2*initial_speed+math.sqrt(4*((initial_speed**2))+8*a1*d_end))/(2*a1)

                    t_end = startTime+holding_timex+t
                    #print 't_start,t_end1', t_start, t_end
                    v_end_edge = initial_speed + a1 * t          # ← 加这一行

                #//% check if the current edge is within the second phase (constant speed)
                elif d_end>d1 and d_end<=(d1+d2):
                    #print 'constant'
                    t = ((d_end-d1)/sp_f)
                    t_end = startTime+holding_timex+t1+t
                    #print 't_start,t_end2', t_start, t_end
                    #print t1,t
                    v_end_edge = sp_f                            # ← 加这一行
                    
                #//% check if the current edge is within the third phase (slow deceleration phase)
                elif d_end>(d1+d2) and d_end<=(d1+d2+d3):
                    #print 'brake',d_end-(d1+d2),a2
                    d_remain=d_end-(d1+d2)
                    if a2==0.0 and d_remain == 0.0:
                        t=0

                    elif a2==0.0 and d_remain != 0.0:

                        cs = initial_speed + a1 * t1 + a2 * t2
                        t = d_remain/cs

                    else:

                        # for calculate purpose
                        abs1 = 4*(sp_f**2)-8*a2*d_remain
                        if (abs(abs1) < 0.01):

                            abs1 = 0.0



                        t = (2*sp_f-math.sqrt(max(abs1,0.0)))/(2*a2)
                    t_end = startTime+holding_timex+t1+t2+t
                    #print 't_start,t_end3', t_start, t_end
                    v_end_edge = sp_f - a2 * t                   # ← 加这一行
                    
                #//% check if the current edge is within the fourth phase (fast deceleration phase)
                elif d_end>(d1+d2+d3):
                    d_remain=d_end-(d1+d2+d3)
                    if segment[4]==2:
                        t = 0
                    elif (a3 == 0.0 and d_remain == 0.0):

                        t = 0.0

                    elif (a3 == 0.0 and d_remain !=0.0):

                        #//% speed from last phase
                        ls = initial_speed + a1*t1 - a2*t3
                        t = d_remain/ls

                    elif segment[2]==0.0:
                        #last segment, a/c will stop

                        t = sp_f4/a3

                    else:

                        #//% for calculate purpose

                        abs1 = 4*((sp_f4**2))-8*a3*d_remain
                        if (abs(abs1) < 0.01):

                            abs1 = 0.0


                        t = (2*sp_f4-math.sqrt(max(abs1,0.0)))/(2*a3)
                    t_end=startTime+holding_timex+t1+t2+t3+t
                    #print 't_start,t_end4', t_start, t_end
                    v_end_edge = sp_f4 - a3 * t                  # ← 加这一行
                    
                    #
                #for d in distance:
                    #if d[0]>=d_start:
                        #t_start=d[1]+startTime
                        #break
                #for d in distance:
                    #if d[0]>=d_end or (d[0]-d_end)<0.01:
                        #t_end=d[1]+startTime
                        #break

                if verbose==True:
                    print('d', d_start, d_end, t_start, t_end)
                if t_start>t_end:
                    print(t_start, t_end, startTime,t1,t2,t3,t)
                    raise ValueError('t_start>t_end')
                    
                    
                # 上面那些 if/elif 会算出 v_end_edge
                
                # 把速度存进去，替换原来的存 edgeTimes 的行：
                if holding_timex==0:
                    edgeTimes[edge[0]].append([t_start, t_end, v_start_edge, v_end_edge])
                else:
                    edgeTimes[edge[0]][-1]=[t_start, t_end, v_start_edge, v_end_edge]
                
                v_start_edge = v_end_edge   # ← 下一条边的起点速度 = 当前边的终点速度
                
                # 后面的代码继续不变
                
                
                timeWindow = G[edge[1]][edge[2]]['tw']
                valid=False
                for tw in timeWindow:
                    #print 'tw',t_start,tw[0] , t_end,tw[1]
                    if tw[0]>=t_start and abs(tw[1]-tw[0])>=abs(t_end-t_start):
                        holding_time = abs(tw[0]-t_start)
                    if t_start>=tw[0] and t_end<=tw[1]:
                        valid=True

                        holding_time=0
                        break


                if edge[0] in pathEdges and valid==False:
                    print('twedge', edge, t_start, t_end, timeWindow, solCounter, valid)
                    #print 'holding_time', holding_time
                if holding_time > 0:
                    #print 'holding_time', holding_time
                    holding_times.append(holding_time+0.1)

                    #t_start=t_start+holding_time
                    #t_end=t_end+holding_time
                    #edgeTimes[edge[0]].append([t_start,t_end])
                    #validSols[-1]=True

                t_start=t_end
                if valid==False:
                    validSols[-1]=False
                    #if holding_enabled==False:
                        #break
            if max(holding_times)==0:
                #tws for all edges are valid
                validSols[-1]=True
                #break
            if holding_enabled == False:
                break
        if holding_timex>0:
            if weightClass=='medium':
                idleFuel = 0.1524
                breakaway_fuel = 3.92-0.46 #difference between 5.14 and starting from 0 for a 14m segment
                breakaway_time = 5.35-2.73

            elif weightClass=='heavy':
                idleFuel=0.3266
                breakaway_fuel = 11.14-2.97 #difference between 5.14 and starting from 0
                breakaway_time = 5.35-2.44
            objSeg[-1][0]+=holding_timex+breakaway_time
            objSeg[-1][1]+=(idleFuel*holding_timex)+breakaway_fuel


    return objSeg, pop, extrapop, validSols, edgeTimes, solRange
#                                                    ^^^^^^^^ 新增*********

def calculateEdgeTimes_sim(startTime,segment,dbEntry,weightClass,segmentEdges,G,multiCosts,preference,evenSelection,pathEdges,xnodes):
    #for turns as 2 edges, fixed turn length
    #segment=[id_seg in_sp en_sp length type holding_time]
    verbose=False
    objectives = [0,0,0]
    objSeg = []
    edgeTimes = {e[0]:[] for e in segmentEdges}
    pop = []
    extrapop = []
    length=segment[3]
    solCount=len(dbEntry)/10
    validSols=[]

    #for n number of paralel edges with diff costs change here: solCount,n
    if segment[4]!=2: #turn
        if evenSelection==True:
            calculatedCosts=[dbEntry[solCounter]*(1)+dbEntry[solCount+solCounter]*(0) for solCounter in range(solCount)] #preference is 1,0 to evenly select wrt time
            calculatedCostsSorted =sorted(calculatedCosts)
            solRange=[calculatedCosts.index(calculatedCostsSorted[0])]

            calculatedCosts2=[dbEntry[solCounter] for solCounter in range(solCount)]
            calculatedCosts3=[dbEntry[solCount+solCounter] for solCounter in range(solCount)]
            minT = calculatedCosts2.index(min(calculatedCosts2))
            minF = calculatedCosts3.index(min(calculatedCosts3))
            if minT not in solRange:
                solRange.append(minT)
            if minF not in solRange:
                solRange.append(minF)
            costRange = max(calculatedCostsSorted)-min(calculatedCostsSorted)
            solIndexes=[]
            for solIndex,calculatedCost in enumerate(calculatedCostsSorted):
                if calculatedCost >= min(calculatedCostsSorted)+((costRange/float(max(2,multiCosts)-1))*(len(solIndexes)+1)):
                    solIndexes.append(solIndex)
            #solIndexes = [5,2,7,1,8,3,6,4]
            for solIndex in range(multiCosts-len(solRange)):
                if solIndex > len(solIndexes)-1:
                    break
                if calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]) not in solRange:
                    solRange.append(calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]))
            solRange=solRange[:multiCosts]
        else:
            calculatedCosts=[dbEntry[solCounter]*preference[0]+dbEntry[solCount+solCounter]*preference[1] for solCounter in range(solCount)]

            #print('calculatedCosts', calculatedCosts)
            calculatedCostsSorted =sorted(calculatedCosts)
            #print('calculatedCostsSorted', calculatedCostsSorted)
            solRange=[calculatedCosts.index(calculatedCostsSorted[i]) for i in range(multiCosts)]
            #print('solRange',solRange)
    else:
        solRange=[0]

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
        #add turns (only if starts/ends at crossing or taxiway)
        turn_len=50 #m half-turn
        if xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway':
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
            tempObjSeg[0]+=(turn_len/5.14) #obj1
            tempObjSeg[1]+=((turn_len/5.14)*2*turnFuel) #obj2
            tempObjSeg[2]+=((turn_len/5.14)*2*turnFuel*hc) #obj3
        if xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway':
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
            tempObjSeg[0]+=(turn_len/5.14) #obj1
            tempObjSeg[1]+=((turn_len/5.14)*2*turnFuel) #obj2
            tempObjSeg[2]+=((turn_len/5.14)*2*turnFuel*hc) #obj3
        objSeg.append(tempObjSeg)
        pop.append(tempPop)
        extrapop.append(tempExtraPop)
        #reconstruct speed profile
        d4 = length - (tempPop[1] + tempPop[2] + tempExtraPop[0])
        d3 = tempExtraPop[0]
        d2 = tempPop[2]
        d1 = tempPop[1]
        initial_speed = segment[1]
        a1 = tempPop[0]
        a2 = tempExtraPop[1]

        a3 = 0.98
        if a1==0.0:
            t1=0.0
        else:
            t1 = (-2*initial_speed+math.sqrt(4*(initial_speed**2)+8*a1*d1))/(2*a1)
        #find out the highest speed when reaching the end of the first phase
        sp_f = initial_speed + a1*t1
        #t2
        t2 = d2 / sp_f
        #t3
        if a2==0.0 and d3 == 0.0:
            t3=0

        elif a2==0.0 and d3 != 0.0:

            cs = initial_speed + a1 * t1 + a2 * t2
            t3 = d3/cs

        else:

            # for calculate purpose
            abs1 = 4*(sp_f**2)-8*a2*d3
            if (abs(abs1) < 0.01):

                abs1 = 0.0



            t3 = (2*sp_f-math.sqrt(max(abs1,0.0)))/(2*a2)

        # t4
        sp_f4 = sp_f - a2 * t3

        if segment[4]==2:
            t4 = 0
        elif (a3 == 0.0 and d4 == 0.0):

            t4 = 0.0

        elif (a3 == 0.0 and d4 !=0.0):

            #//% speed from last phase
            ls = initial_speed + a1*t1 - a2*t3
            t4 = d4/ls

        elif segment[2]==0.0:
            #last segment, a/c will stop

            t4 = sp_f4/a3

        else:

            #//% for calculate purpose

            abs1 = 4*((sp_f4**2))-8*a3*d4
            if (abs(abs1) < 0.01):

                abs1 = 0.0


            t4 = (2*sp_f4-math.sqrt(max(abs1,0.0)))/(2*a3)

        #//% time
        t = t1 + t2 + t3 + t4
        if verbose==True:
            print('t',t1,t2,t3,t4, t)
            print('dist', d1+d2+d3+d4)
        #

        #
        distance=[]
        #for t in range(int(t1*100)):
            #t=t/100.0
            #v=initial_speed+a1*t
            #s = initial_speed*t+0.5*a1*(t**2)
            #distance.append([s,t])
            ##print s, t, a1,v
        #if verbose==True:
            #print 'sd1',s,d1
        #v=initial_speed+a1*t1
        #s = initial_speed*t1+0.5*a1*(t1**2)
        #distance.append([s,t1])
        ##print 'd1', distance
        ##print t2
        #for t in range(int(t2*100)):
            #t=t/100.0
            #v=initial_speed+a1*t1
            #s=v*t
            #distance.append([d1+s,t+t1])
            ##print s,t
        #if verbose==True:
            #print 'sd2',s,d2
        #s = v*t2
        #distance.append([d1+s,t2+t1])
        ##print 'd2', distance
        ##print len(distance)

        #for t in range(int(t3*100)):
            #t=t/100.0
            #v=initial_speed+a1*t1
            #s = (initial_speed+ a1*t1)*t-0.5*a2*(t**2)
            #distance.append([d1+d2+s,t+t1+t2])

        #if verbose==True:
            #print 'sd3',s,d3

        #s = (initial_speed+ a1*t1)*t3-0.5*a2*(t3**2)
        #distance.append([d1+d2+s,t1+t2+t3])
        ##print 'd3', distance
        #for t in range(int(t4*100)):
            #t=t/100.0
            #v3=initial_speed+a1*t1-a2*t3
            #s=v3*t-0.5*a3*(t**2)
            #distance.append([d1+d2+d3+s,t+t1+t2+t3])

        #if verbose==True:
            #print 'sd4',s,d4, v3
        #v3=initial_speed+a1*t1-a2*t3
        #s=v3*t4-0.5*a3*(t4**2)
        #distance.append([d1+d2+d3+s,t2+t1+t3+t4])
        #for dd in distance:
            #print dd
        t_start=startTime
        #print 't_start', t_start
        t_end=startTime
        validSols.append(True)
        for edge_index,edge in enumerate(segmentEdges):
            d_start = sum([float(e[4]) for e in segmentEdges[0:edge_index]])
            d_end = sum([float(e[4]) for e in segmentEdges[0:edge_index+1]])
            #print 'distance', distance,d_end
            #
            #% check if the current edge is within the first phase (acceleration phase) of the segment
            if d_end<=d1:

                #//% calculate the time needed for the current edges
                if (a1==0):
                    t = 0.0
                else:

                    t = (-2*initial_speed+math.sqrt(4*((initial_speed**2))+8*a1*d_end))/(2*a1)

                t_end = startTime+t

            #//% check if the current edge is within the second phase (constant speed)
            elif d_end>d1 and d_end<=(d1+d2):
                #print 'constant'
                t = ((d_end-d1)/sp_f)
                t_end = startTime+t1+t
                #print t1,t
            #//% check if the current edge is within the third phase (slow deceleration phase)
            elif d_end>(d1+d2) and d_end<=(d1+d2+d3):
                #print 'brake',d_end-(d1+d2),a2
                d_remain=d_end-(d1+d2)
                if a2==0.0 and d_remain == 0.0:
                    t=0

                elif a2==0.0 and d_remain != 0.0:

                    cs = initial_speed + a1 * t1 + a2 * t2
                    t = d_remain/cs

                else:

                    # for calculate purpose
                    abs1 = 4*(sp_f**2)-8*a2*d_remain
                    if (abs(abs1) < 0.01):

                        abs1 = 0.0



                    t = (2*sp_f-math.sqrt(max(abs1,0.0)))/(2*a2)
                t_end = startTime+t1+t2+t
            #//% check if the current edge is within the fourth phase (fast deceleration phase)
            elif d_end>(d1+d2+d3):
                d_remain=d_end-(d1+d2+d3)
                if segment[4]==2:
                    t = 0
                elif (a3 == 0.0 and d_remain == 0.0):

                    t = 0.0

                elif (a3 == 0.0 and d_remain !=0.0):

                    #//% speed from last phase
                    ls = initial_speed + a1*t1 - a2*t3
                    t = d_remain/ls

                elif segment[2]==0.0:
                    #last segment, a/c will stop

                    t = sp_f4/a3

                else:

                    #//% for calculate purpose

                    abs1 = 4*((sp_f4**2))-8*a3*d_remain
                    if (abs(abs1) < 0.01):

                        abs1 = 0.0


                    t = (2*sp_f4-math.sqrt(max(abs1,0.0)))/(2*a3)
                t_end=startTime+t1+t2+t3+t
                #
            #for d in distance:
                #if d[0]>=d_start:
                    #t_start=d[1]+startTime
                    #break
            #for d in distance:
                #if d[0]>=d_end or (d[0]-d_end)<0.01:
                    #t_end=d[1]+startTime
                    #break
            #print 'sss', t_start,t_end, edge_index
            if edge_index==0 and (xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway'):
                #print 'adding turn1', t_end, t_end+turn_len/5.14, edge
                t_end+=turn_len/5.14
                startTime+=turn_len/5.14

            if edge_index==len(segmentEdges)-1 and (xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway'):
                #print 'adding turn2', t_end, t_end+turn_len/5.14, edge
                t_end+=turn_len/5.14
            if verbose==True:
                print('d', d_start, d_end, t_start, t_end)
            if t_start>t_end:
                print(t_start, t_end, startTime,t1,t2,t3,t)
                raise ValueError('t_start>t_end')
            edgeTimes[edge[0]].append([t_start,t_end])
            timeWindow = G[edge[1]][edge[2]]['tw']
            valid=False
            for tw in timeWindow:
                if t_start>=tw[0] and t_end<=tw[1]:
                    valid=True
                    break

            if valid==False:
                validSols[-1]=False

                #break
            if edge[0] in pathEdges:
                print('twedge', edge, t_start, t_end, timeWindow, solCounter, valid)
            t_start=t_end
        #add half-turns



    return objSeg,pop,extrapop, validSols, edgeTimes

def calculateEdgeTimes_sim2(startTime,segment,dbEntry,weightClass,segmentEdges,G,multiCosts,preference,evenSelection,pathEdges,holding_enabled,xnodes):
    #for turns as 2 edges
    #segment=[id_seg in_sp en_sp length type holding_time]
    verbose=False
    objectives = [0,0,0]
    objSeg = []
    edgeTimes = {e[0]:[] for e in segmentEdges}
    pop = []
    extrapop = []
    length=segment[3]
    solCount=int(len(dbEntry)/10)
    validSols=[]
    #holding_enabled=True

    #for n number of paralel edges with diff costs change here: solCount,n
    if segment[4]!=2: #turn
        if evenSelection==True:
            calculatedCosts=[dbEntry[solCounter]*(1)+dbEntry[solCount+solCounter]*(0) for solCounter in range(solCount)] #preference is 1,0 to evenly select wrt time
            calculatedCostsSorted =sorted(calculatedCosts)
            solRange=[calculatedCosts.index(calculatedCostsSorted[0])]

            calculatedCosts2=[dbEntry[solCounter] for solCounter in range(solCount)]
            calculatedCosts3=[dbEntry[solCount+solCounter] for solCounter in range(solCount)]
            minT = calculatedCosts2.index(min(calculatedCosts2))
            minF = calculatedCosts3.index(min(calculatedCosts3))
            if minT not in solRange:
                solRange.append(minT)
            if minF not in solRange:
                solRange.append(minF)
            costRange = max(calculatedCostsSorted)-min(calculatedCostsSorted)
            solIndexes=[]
            for solIndex,calculatedCost in enumerate(calculatedCostsSorted):
                if calculatedCost >= min(calculatedCostsSorted)+((costRange/float(max(2,multiCosts)-1))*(len(solIndexes)+1)):
                    solIndexes.append(solIndex)
            #solIndexes = [5,2,7,1,8,3,6,4]
            for solIndex in range(multiCosts-len(solRange)):
                if solIndex > len(solIndexes)-1:
                    break
                if calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]) not in solRange:
                    solRange.append(calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]))
            solRange=solRange[:multiCosts]
        else:
            calculatedCosts=[dbEntry[solCounter]*preference[0]+dbEntry[solCount+solCounter]*preference[1] for solCounter in range(solCount)]

            #print('calculatedCosts', calculatedCosts)
            calculatedCostsSorted =sorted(calculatedCosts)
            #print('calculatedCostsSorted', calculatedCostsSorted)
            solRange=[calculatedCosts.index(calculatedCostsSorted[i]) for i in range(multiCosts)]
            #print('solRange',solRange)
    else:
        solRange=[0]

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
        #add turns (only if starts/ends at crossing or taxiway)
        turn_ids=[]
        if xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway' or xnodes[segmentEdges[0][1]][6] == 'pushback':
            turn_len=float(segmentEdges[0][4]) #m half-turn
            turn_ids.append(segmentEdges[0][0])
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
            tempObjSeg[0]+=(turn_len/5.14) #obj1
            tempObjSeg[1]+=((turn_len/5.14)*2*turnFuel) #obj2
            tempObjSeg[2]+=((turn_len/5.14)*2*turnFuel*hc) #obj3
        if xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway' or xnodes[segmentEdges[-1][2]][6] == 'pushback':
            turn_len=float(segmentEdges[-1][4]) #m half-turn
            turn_ids.append(segmentEdges[-1][0])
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
            tempObjSeg[0]+=(turn_len/5.14) #obj1
            tempObjSeg[1]+=((turn_len/5.14)*2*turnFuel) #obj2
            tempObjSeg[2]+=((turn_len/5.14)*2*turnFuel*hc) #obj3
        objSeg.append(tempObjSeg)
        pop.append(tempPop)
        extrapop.append(tempExtraPop)
        #reconstruct speed profile
        d4 = length - (tempPop[1] + tempPop[2] + tempExtraPop[0])
        d3 = tempExtraPop[0]
        d2 = tempPop[2]
        d1 = tempPop[1]
        initial_speed = segment[1]
        a1 = tempPop[0]
        a2 = tempExtraPop[1]

        a3 = 0.98
        if a1==0.0:
            t1=0.0
        else:
            t1 = (-2*initial_speed+math.sqrt(4*(initial_speed**2)+8*a1*d1))/(2*a1)
        #find out the highest speed when reaching the end of the first phase
        sp_f = initial_speed + a1*t1
        #t2
        t2 = d2 / sp_f
        #t3
        if a2==0.0 and d3 == 0.0:
            t3=0

        elif a2==0.0 and d3 != 0.0:

            cs = initial_speed + a1 * t1 + a2 * t2
            t3 = d3/cs

        else:

            # for calculate purpose
            abs1 = 4*(sp_f**2)-8*a2*d3
            if (abs(abs1) < 0.01):

                abs1 = 0.0



            t3 = (2*sp_f-math.sqrt(max(abs1,0.0)))/(2*a2)

        # t4
        sp_f4 = sp_f - a2 * t3

        if segment[4]==2:
            t4 = 0
        elif (a3 == 0.0 and d4 == 0.0):

            t4 = 0.0

        elif (a3 == 0.0 and d4 !=0.0):

            #//% speed from last phase
            ls = initial_speed + a1*t1 - a2*t3
            t4 = d4/ls

        elif segment[2]==0.0:
            #last segment, a/c will stop

            t4 = sp_f4/a3

        else:

            #//% for calculate purpose

            abs1 = 4*((sp_f4**2))-8*a3*d4
            if (abs(abs1) < 0.01):

                abs1 = 0.0


            t4 = (2*sp_f4-math.sqrt(max(abs1,0.0)))/(2*a3)

        #//% time
        t = t1 + t2 + t3 + t4
        if verbose==True:
            print('t',t1,t2,t3,t4, t)
            print('dist', d1+d2+d3+d4)
        #

        #
        distance=[]
        #for t in range(int(t1*100)):
            #t=t/100.0
            #v=initial_speed+a1*t
            #s = initial_speed*t+0.5*a1*(t**2)
            #distance.append([s,t])
            ##print s, t, a1,v
        #if verbose==True:
            #print 'sd1',s,d1
        #v=initial_speed+a1*t1
        #s = initial_speed*t1+0.5*a1*(t1**2)
        #distance.append([s,t1])
        ##print 'd1', distance
        ##print t2
        #for t in range(int(t2*100)):
            #t=t/100.0
            #v=initial_speed+a1*t1
            #s=v*t
            #distance.append([d1+s,t+t1])
            ##print s,t
        #if verbose==True:
            #print 'sd2',s,d2
        #s = v*t2
        #distance.append([d1+s,t2+t1])
        ##print 'd2', distance
        ##print len(distance)

        #for t in range(int(t3*100)):
            #t=t/100.0
            #v=initial_speed+a1*t1
            #s = (initial_speed+ a1*t1)*t-0.5*a2*(t**2)
            #distance.append([d1+d2+s,t+t1+t2])

        #if verbose==True:
            #print 'sd3',s,d3

        #s = (initial_speed+ a1*t1)*t3-0.5*a2*(t3**2)
        #distance.append([d1+d2+s,t1+t2+t3])
        ##print 'd3', distance
        #for t in range(int(t4*100)):
            #t=t/100.0
            #v3=initial_speed+a1*t1-a2*t3
            #s=v3*t-0.5*a3*(t**2)
            #distance.append([d1+d2+d3+s,t+t1+t2+t3])

        #if verbose==True:
            #print 'sd4',s,d4, v3
        #v3=initial_speed+a1*t1-a2*t3
        #s=v3*t4-0.5*a3*(t4**2)
        #distance.append([d1+d2+d3+s,t2+t1+t3+t4])
        #for dd in distance:
            #print dd
        holding_timex=-1
        holding_times=[0]
        holding_time=0
        t_start=startTime
        #print 't_start', t_start
        t_end=startTime
        #print '1t_start,t_end', t_start, t_end
        validSols.append(True)
        while holding_timex<0 or validSols[-1]==False and holding_timex<3000:
            holding_timex=max((holding_timex,0))
            holding_timex+= max(holding_times)
            #print segment
            #if holding_timex>0:
                #print 'x', 'holding_time', holding_timex, holding_times
            t_start=startTime+holding_timex
            #print 't_start', t_start
            t_end=startTime+holding_timex
            #print 't_start,t_end', t_start, t_end
            holding_times=[0]

            for edge_index,edge in enumerate(segmentEdges):
                d_start = sum([float(e[4]) for e in segmentEdges[0:edge_index] if e[0] not in turn_ids])
                d_end = sum([float(e[4]) for e in segmentEdges[0:edge_index+1] if e[0] not in turn_ids])
                #print 'distance', distance,d_end
                #
                #% check if the current edge is within the first phase (acceleration phase) of the segment
                if d_end<=d1:

                    #//% calculate the time needed for the current edges
                    if (a1==0):
                        t = 0.0
                    else:

                        t = (-2*initial_speed+math.sqrt(4*((initial_speed**2))+8*a1*d_end))/(2*a1)

                    t_end = startTime+holding_timex+t
                    #print 't_start,t_end1', t_start, t_end

                #//% check if the current edge is within the second phase (constant speed)
                elif d_end>d1 and d_end<=(d1+d2):
                    #print 'constant'
                    t = ((d_end-d1)/sp_f)
                    t_end = startTime+holding_timex+t1+t
                    #print 't_start,t_end2', t_start, t_end
                    #print t1,t
                #//% check if the current edge is within the third phase (slow deceleration phase)
                elif d_end>(d1+d2) and d_end<=(d1+d2+d3):
                    #print 'brake',d_end-(d1+d2),a2
                    d_remain=d_end-(d1+d2)
                    if a2==0.0 and d_remain == 0.0:
                        t=0

                    elif a2==0.0 and d_remain != 0.0:

                        cs = initial_speed + a1 * t1 + a2 * t2
                        t = d_remain/cs

                    else:

                        # for calculate purpose
                        abs1 = 4*(sp_f**2)-8*a2*d_remain
                        if (abs(abs1) < 0.01):

                            abs1 = 0.0



                        t = (2*sp_f-math.sqrt(max(abs1,0.0)))/(2*a2)
                    t_end = startTime+holding_timex+t1+t2+t
                    #print 't_start,t_end3', t_start, t_end
                #//% check if the current edge is within the fourth phase (fast deceleration phase)
                elif d_end>(d1+d2+d3):
                    d_remain=d_end-(d1+d2+d3)
                    if segment[4]==2:
                        t = 0
                    elif (a3 == 0.0 and d_remain == 0.0):

                        t = 0.0

                    elif (a3 == 0.0 and d_remain !=0.0):

                        #//% speed from last phase
                        ls = initial_speed + a1*t1 - a2*t3
                        t = d_remain/ls

                    elif segment[2]==0.0:
                        #last segment, a/c will stop

                        t = sp_f4/a3

                    else:

                        #//% for calculate purpose

                        abs1 = 4*((sp_f4**2))-8*a3*d_remain
                        if (abs(abs1) < 0.01):

                            abs1 = 0.0


                        t = (2*sp_f4-math.sqrt(max(abs1,0.0)))/(2*a3)
                    t_end=startTime+holding_timex+t1+t2+t3+t
                    #print 't_start,t_end4', t_start, t_end
                    #
                #for d in distance:
                    #if d[0]>=d_start:
                        #t_start=d[1]+startTime
                        #break
                #for d in distance:
                    #if d[0]>=d_end or (d[0]-d_end)<0.01:
                        #t_end=d[1]+startTime
                        #break
                if edge_index==0 and (xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway' or xnodes[segmentEdges[0][1]][6] == 'pushback'):
                    #print 'adding turn1', t_end, t_end+turn_len/5.14, edge
                    turn_len=float(segmentEdges[0][4]) #m half-turn
                    t_end+=turn_len/5.14
                    startTime+=turn_len/5.14

                elif edge_index==len(segmentEdges)-1 and (xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway' or xnodes[segmentEdges[-1][2]][6] == 'pushback'):
                    #print 'adding turn2', t_end, t_end+turn_len/5.14, edge
                    turn_len=float(segmentEdges[-1][4]) #m half-turn
                    t_end+=turn_len/5.14

                if verbose==True:
                    print('d', d_start, d_end, t_start, t_end)
                if t_start>t_end:
                    print(t_start, t_end, startTime,t1,t2,t3,t)
                    raise ValueError('t_start>t_end')
                if holding_timex==0:
                    edgeTimes[edge[0]].append([t_start,t_end])
                else:
                    edgeTimes[edge[0]][-1]=[t_start,t_end]
                timeWindow = G[edge[1]][edge[2]]['tw']
                valid=False
                for tw in timeWindow:
                    #print 'tw',t_start,tw[0] , t_end,tw[1]
                    if tw[0]>=t_start and abs(tw[1]-tw[0])>=abs(t_end-t_start):
                        holding_time = abs(tw[0]-t_start)
                    if t_start>=tw[0] and t_end<=tw[1]:
                        valid=True

                        holding_time=0
                        break


                if edge[0] in pathEdges and valid==False:
                    print('twedge', edge, t_start, t_end, timeWindow, solCounter, valid)
                    #print 'holding_time', holding_time
                if holding_time > 0:
                    #print 'holding_time', holding_time
                    holding_times.append(holding_time+0.1)

                    #t_start=t_start+holding_time
                    #t_end=t_end+holding_time
                    #edgeTimes[edge[0]].append([t_start,t_end])
                    #validSols[-1]=True

                t_start=t_end
                if valid==False:
                    validSols[-1]=False
                    #if holding_enabled==False:
                        #break
            if max(holding_times)==0:
                #tws for all edges are valid
                validSols[-1]=True
                #break
            if holding_enabled == False:
                break
        if holding_timex>0:
            if weightClass=='medium':
                idleFuel = 0.1524
                breakaway_fuel = 3.92-0.46 #difference between 5.14 and starting from 0 for a 14m segment
                breakaway_time = 5.35-2.73

            elif weightClass=='heavy':
                idleFuel=0.3266
                breakaway_fuel = 11.14-2.97 #difference between 5.14 and starting from 0
                breakaway_time = 5.35-2.44
            objSeg[-1][0]+=holding_timex+breakaway_time
            objSeg[-1][1]+=(idleFuel*holding_timex)+breakaway_fuel





    return objSeg,pop,extrapop, validSols, edgeTimes

def calculateEdgeTimes_sim3(startTime,segment,dbEntry,weightClass,segmentEdges,G,multiCosts,preference,evenSelection,pathEdges,xnodes):
    #for time and nr of turns as objective
    #segment=[id_seg in_sp en_sp length type holding_time]
    verbose=False
    objectives = [0,0,0]
    objSeg = []
    edgeTimes = {e[0]:[] for e in segmentEdges}
    pop = []
    extrapop = []
    length=segment[3]
    solCount=len(dbEntry)/10
    validSols=[]
    holding_enabled=True
    constant_speed=7.0

    #for n number of paralel edges with diff costs change here: solCount,n
    if segment[4]!=2: #turn
        if evenSelection==True:
            calculatedCosts=[dbEntry[solCounter]*(1)+dbEntry[solCount+solCounter]*(0) for solCounter in range(solCount)] #preference is 1,0 to evenly select wrt time
            calculatedCostsSorted =sorted(calculatedCosts)
            solRange=[calculatedCosts.index(calculatedCostsSorted[0])]

            calculatedCosts2=[dbEntry[solCounter] for solCounter in range(solCount)]
            calculatedCosts3=[dbEntry[solCount+solCounter] for solCounter in range(solCount)]
            minT = calculatedCosts2.index(min(calculatedCosts2))
            minF = calculatedCosts3.index(min(calculatedCosts3))
            if minT not in solRange:
                solRange.append(minT)
            if minF not in solRange:
                solRange.append(minF)
            costRange = max(calculatedCostsSorted)-min(calculatedCostsSorted)
            solIndexes=[]
            for solIndex,calculatedCost in enumerate(calculatedCostsSorted):
                if calculatedCost >= min(calculatedCostsSorted)+((costRange/float(max(2,multiCosts)-1))*(len(solIndexes)+1)):
                    solIndexes.append(solIndex)
            #solIndexes = [5,2,7,1,8,3,6,4]
            for solIndex in range(multiCosts-len(solRange)):
                if solIndex > len(solIndexes)-1:
                    break
                if calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]) not in solRange:
                    solRange.append(calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]]))
            solRange=solRange[:multiCosts]
        else:
            calculatedCosts=[dbEntry[solCounter]*preference[0]+dbEntry[solCount+solCounter]*preference[1] for solCounter in range(solCount)]

            #print('calculatedCosts', calculatedCosts)
            calculatedCostsSorted =sorted(calculatedCosts)
            #print('calculatedCostsSorted', calculatedCostsSorted)
            solRange=[calculatedCosts.index(calculatedCostsSorted[i]) for i in range(multiCosts)]
            #print('solRange',solRange)
    else:
        solRange=[0]

    for solCounter in solRange:
        tempObjSeg = []
        tempPop =[]
        tempExtraPop =[]
        if segment[4]==1 and segment[1]>0:
            #straigth segment and in database and initial speed > 0 (=5.14)
            tempObjSeg.append(length/constant_speed) #new obj1
            tempObjSeg.append(0) #new obj2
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
            tempObjSeg.append(length/constant_speed) #new obj1
            tempObjSeg.append(1) #new obj2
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
            tempObjSeg.append(length/constant_speed) #new obj1
            tempObjSeg.append(0) #new obj2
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
            tempObjSeg.append(length/constant_speed) #new obj1
            tempObjSeg.append(0) #new obj2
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
            tempObjSeg.append(length/constant_speed) #new obj1
            tempObjSeg.append(0) #new obj2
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
        #add turns (only if starts/ends at crossing or taxiway)
        turn_ids=[]
        if xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway':
            turn_len=float(segmentEdges[0][4]) #m half-turn
            turn_ids.append(segmentEdges[0][0])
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
            tempObjSeg[0]+=(turn_len/5.14) #new obj1
            tempObjSeg[1]+=(0.5) #new obj2
            tempObjSeg[2]+=(turn_len/5.14) #obj1
            tempObjSeg[3]+=((turn_len/5.14)*2*turnFuel) #obj2
            tempObjSeg[4]+=((turn_len/5.14)*2*turnFuel*hc) #obj3
        if xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway':
            turn_len=float(segmentEdges[-1][4]) #m half-turn
            turn_ids.append(segmentEdges[-1][0])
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
            tempObjSeg[0]+=(turn_len/5.14) #new obj1
            tempObjSeg[1]+=(0.5) #new obj2
            tempObjSeg[2]+=(turn_len/5.14) #obj1
            tempObjSeg[3]+=((turn_len/5.14)*2*turnFuel) #obj2
            tempObjSeg[4]+=((turn_len/5.14)*2*turnFuel*hc) #obj3
        objSeg.append(tempObjSeg)
        pop.append(tempPop)
        extrapop.append(tempExtraPop)
        #reconstruct speed profile
        d4 = length - (tempPop[1] + tempPop[2] + tempExtraPop[0])
        d3 = tempExtraPop[0]
        d2 = tempPop[2]
        d1 = tempPop[1]
        initial_speed = segment[1]
        a1 = tempPop[0]
        a2 = tempExtraPop[1]

        a3 = 0.98
        if a1==0.0:
            t1=0.0
        else:
            t1 = (-2*initial_speed+math.sqrt(4*(initial_speed**2)+8*a1*d1))/(2*a1)
        #find out the highest speed when reaching the end of the first phase
        sp_f = initial_speed + a1*t1
        #t2
        t2 = d2 / sp_f
        #t3
        if a2==0.0 and d3 == 0.0:
            t3=0

        elif a2==0.0 and d3 != 0.0:

            cs = initial_speed + a1 * t1 + a2 * t2
            t3 = d3/cs

        else:

            # for calculate purpose
            abs1 = 4*(sp_f**2)-8*a2*d3
            if (abs(abs1) < 0.01):

                abs1 = 0.0



            t3 = (2*sp_f-math.sqrt(max(abs1,0.0)))/(2*a2)

        # t4
        sp_f4 = sp_f - a2 * t3

        if segment[4]==2:
            t4 = 0
        elif (a3 == 0.0 and d4 == 0.0):

            t4 = 0.0

        elif (a3 == 0.0 and d4 !=0.0):

            #//% speed from last phase
            ls = initial_speed + a1*t1 - a2*t3
            t4 = d4/ls

        elif segment[2]==0.0:
            #last segment, a/c will stop

            t4 = sp_f4/a3

        else:

            #//% for calculate purpose

            abs1 = 4*((sp_f4**2))-8*a3*d4
            if (abs(abs1) < 0.01):

                abs1 = 0.0


            t4 = (2*sp_f4-math.sqrt(max(abs1,0.0)))/(2*a3)

        #//% time
        t = t1 + t2 + t3 + t4
        if verbose==True:
            print('t',t1,t2,t3,t4, t)
            print('dist', d1+d2+d3+d4)
        #

        #
        distance=[]
        #for t in range(int(t1*100)):
            #t=t/100.0
            #v=initial_speed+a1*t
            #s = initial_speed*t+0.5*a1*(t**2)
            #distance.append([s,t])
            ##print s, t, a1,v
        #if verbose==True:
            #print 'sd1',s,d1
        #v=initial_speed+a1*t1
        #s = initial_speed*t1+0.5*a1*(t1**2)
        #distance.append([s,t1])
        ##print 'd1', distance
        ##print t2
        #for t in range(int(t2*100)):
            #t=t/100.0
            #v=initial_speed+a1*t1
            #s=v*t
            #distance.append([d1+s,t+t1])
            ##print s,t
        #if verbose==True:
            #print 'sd2',s,d2
        #s = v*t2
        #distance.append([d1+s,t2+t1])
        ##print 'd2', distance
        ##print len(distance)

        #for t in range(int(t3*100)):
            #t=t/100.0
            #v=initial_speed+a1*t1
            #s = (initial_speed+ a1*t1)*t-0.5*a2*(t**2)
            #distance.append([d1+d2+s,t+t1+t2])

        #if verbose==True:
            #print 'sd3',s,d3

        #s = (initial_speed+ a1*t1)*t3-0.5*a2*(t3**2)
        #distance.append([d1+d2+s,t1+t2+t3])
        ##print 'd3', distance
        #for t in range(int(t4*100)):
            #t=t/100.0
            #v3=initial_speed+a1*t1-a2*t3
            #s=v3*t-0.5*a3*(t**2)
            #distance.append([d1+d2+d3+s,t+t1+t2+t3])

        #if verbose==True:
            #print 'sd4',s,d4, v3
        #v3=initial_speed+a1*t1-a2*t3
        #s=v3*t4-0.5*a3*(t4**2)
        #distance.append([d1+d2+d3+s,t2+t1+t3+t4])
        #for dd in distance:
            #print dd
        #t_start=startTime
        ##print 't_start', t_start
        #t_end=startTime
        #validSols.append(True)
        #for edge_index,edge in enumerate(segmentEdges):
            #d_start = sum([float(e[4]) for e in segmentEdges[0:edge_index] if e[0] not in turn_ids])
            #d_end = sum([float(e[4]) for e in segmentEdges[0:edge_index+1] if e[0] not in turn_ids])
            ##print 'distance', distance,d_end
            ##
            ##% check if the current edge is within the first phase (acceleration phase) of the segment
            #if d_end<=d1:

                ##//% calculate the time needed for the current edges
                #if (a1==0):
                    #t = 0.0
                #else:

                    #t = (-2*initial_speed+math.sqrt(4*((initial_speed**2))+8*a1*d_end))/(2*a1)

                #t_end = startTime+t

            ##//% check if the current edge is within the second phase (constant speed)
            #elif d_end>d1 and d_end<=(d1+d2):
                ##print 'constant'
                #t = ((d_end-d1)/sp_f)
                #t_end = startTime+t1+t
                ##print t1,t
            ##//% check if the current edge is within the third phase (slow deceleration phase)
            #elif d_end>(d1+d2) and d_end<=(d1+d2+d3):
                ##print 'brake',d_end-(d1+d2),a2
                #d_remain=d_end-(d1+d2)
                #if a2==0.0 and d_remain == 0.0:
                    #t=0

                #elif a2==0.0 and d_remain <> 0.0:

                    #cs = initial_speed + a1 * t1 + a2 * t2
                    #t = d_remain/cs

                #else:

                    ## for calculate purpose
                    #abs1 = 4*(sp_f**2)-8*a2*d_remain
                    #if (abs(abs1) < 0.01):

                        #abs1 = 0.0



                    #t = (2*sp_f-math.sqrt(max(abs1,0.0)))/(2*a2)
                #t_end = startTime+t1+t2+t
            ##//% check if the current edge is within the fourth phase (fast deceleration phase)
            #elif d_end>(d1+d2+d3):
                #d_remain=d_end-(d1+d2+d3)
                #if segment[4]==2:
                    #t = 0
                #elif (a3 == 0.0 and d_remain == 0.0):

                    #t = 0.0

                #elif (a3 == 0.0 and d_remain <>0.0):

                    ##//% speed from last phase
                    #ls = initial_speed + a1*t1 - a2*t3
                    #t = d_remain/ls

                #elif segment[2]==0.0:
                    ##last segment, a/c will stop

                    #t = sp_f4/a3

                #else:

                    ##//% for calculate purpose

                    #abs1 = 4*((sp_f4**2))-8*a3*d_remain
                    #if (abs(abs1) < 0.01):

                        #abs1 = 0.0


                    #t = (2*sp_f4-math.sqrt(max(abs1,0.0)))/(2*a3)
                #t_end=startTime+t1+t2+t3+t
                ##
            ##for d in distance:
                ##if d[0]>=d_start:
                    ##t_start=d[1]+startTime
                    ##break
            ##for d in distance:
                ##if d[0]>=d_end or (d[0]-d_end)<0.01:
                    ##t_end=d[1]+startTime
                    ##break
            ##print 'sss', t_start,t_end, edge_index
            #if edge_index==0 and (xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway'):
                ##print 'adding turn1', t_end, t_end+turn_len/5.14, edge
                #turn_len=float(segmentEdges[0][4]) #m half-turn
                #t_end+=turn_len/5.14
                #startTime+=turn_len/5.14

            #if edge_index==len(segmentEdges)-1 and (xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway'):
                ##print 'adding turn2', t_end, t_end+turn_len/5.14, edge
                #turn_len=float(segmentEdges[-1][4]) #m half-turn
                #t_end+=turn_len/5.14
            #if verbose==True:
                #print 'd', d_start, d_end, t_start, t_end
            #if t_start>t_end:
                #print t_start, t_end, startTime,t1,t2,t3,t
                #raise ValueError('t_start>t_end')
            #edgeTimes[edge[0]].append([t_start,t_end])
            #timeWindow = G[edge[1]][edge[2]]['tw']
            ##valid=False
            #for tw in timeWindow:
                #if t_start>=tw[0] and t_end<=tw[1]:
                    #valid=True
                    #break

            ##if valid==False: #in this routing we don't care about TWs
                ##validSols[-1]=False

                ##break
            #if edge[0] in pathEdges:
                #print 'twedge', edge, t_start, t_end, timeWindow, solCounter, valid
            #t_start=t_end
        ##add half-turns
        holding_timex=-1
        holding_times=[0]
        holding_time=0
        t_start=startTime
        #print 't_start', t_start
        t_end=startTime
        #print '1t_start,t_end', t_start, t_end
        validSols.append(True)
        while holding_timex<0 or validSols[-1]==False and holding_timex<3000:
            holding_timex=max((holding_timex,0))
            holding_timex+= max(holding_times)
            #print segment
            #if holding_timex>0:
                #print 'x', 'holding_time', holding_timex, holding_times
            t_start+=holding_timex
            #print 't_start', t_start
            t_end+=holding_timex
            #print 't_start,t_end', t_start, t_end
            holding_times=[0]

            for edge_index,edge in enumerate(segmentEdges):

                if edge_index==0 and (xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway' or xnodes[segmentEdges[0][1]][6] == 'pushback'):
                    #print 'adding turn1', t_end, t_end+turn_len/5.14, edge
                    turn_len=float(segmentEdges[0][4]) #m half-turn
                    t_end+=turn_len/5.14
                    startTime+=turn_len/5.14


                elif edge_index==len(segmentEdges)-1 and (xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway' or xnodes[segmentEdges[-1][2]][6] == 'pushback'):
                    #print 'adding turn2', t_end, t_end+turn_len/5.14, edge
                    turn_len=float(segmentEdges[-1][4]) #m half-turn
                    t_end+=turn_len/5.14
                else:

                    #//% calculate the time needed for the current edges


                    t = float(edge[4])/constant_speed

                    t_end+=t

                #print 't', t_start, t_end, startTime,float(edge[4]),constant_speed
                if t_start>t_end:
                    print(t_start, t_end, startTime,t)
                    raise ValueError('t_start>t_end')
                if holding_timex==0:
                    edgeTimes[edge[0]].append([t_start,t_end])
                else:
                    edgeTimes[edge[0]][-1]=[t_start,t_end]
                timeWindow = G[edge[1]][edge[2]]['tw']
                valid=False
                for tw in timeWindow:
                    #print 'tw',t_start,tw[0] , t_end,tw[1]
                    if tw[0]>=t_start and abs(tw[1]-tw[0])>=abs(t_end-t_start):
                        holding_time = abs(tw[0]-t_start)
                    if t_start>=tw[0] and t_end<=tw[1]:
                        valid=True

                        holding_time=0
                        break


                if edge[0] in pathEdges and valid==False:
                    print('twedge', edge, t_start, t_end, timeWindow, solCounter, valid)
                    #print 'holding_time', holding_time
                if holding_time > 0:
                    #print 'holding_time', holding_time
                    holding_times.append(holding_time+0.1)

                    #t_start=t_start+holding_time
                    #t_end=t_end+holding_time
                    #edgeTimes[edge[0]].append([t_start,t_end])
                    #validSols[-1]=True

                t_start=t_end
                if valid==False:
                    validSols[-1]=False
                    #if holding_enabled==False:
                        #break
            if max(holding_times)==0:
                #tws for all edges are valid
                validSols[-1]=True
                #break
            if holding_enabled == False:
                break
        if holding_timex>0:
            #print 'holding_timex', holding_timex
            if weightClass=='medium':
                idleFuel = 0.1524
                breakaway_fuel = 3.92-0.46 #difference between 5.14 and starting from 0 for a 14m segment
                breakaway_time = 5.35-2.73

            elif weightClass=='heavy':
                idleFuel=0.3266
                breakaway_fuel = 11.14-2.97 #difference between 5.14 and starting from 0
                breakaway_time = 5.35-2.44
            objSeg[-1][0]+=holding_timex


    return objSeg,pop,extrapop, validSols, edgeTimes

def calculateEdgeTimes_sim_constant(startTime,segment,constant_speed,weightClass,segmentEdges,G,multiCosts,preference,evenSelection,pathEdges,xnodes):
    #for time and nr of turns as objective, constant speed
    #segment=[id_seg in_sp en_sp length type holding_time]
    holding_enabled=True
    verbose=False
    objectives = [0,0,0]
    objSeg = []
    edgeTimes = {e[0]:[] for e in segmentEdges}
    pop = []
    extrapop = []
    length=segment[3]
    #solCount=len(dbEntry)/10
    validSols=[]


    #print 'constant_speed', constant_speed, segment

    tempObjSeg = []
    tempPop =[]
    tempExtraPop =[]
    if segment[4]==1 and segment[1]>0:
        #straigth segment and in database and initial speed > 0 (=5.14)
        tempObjSeg.append(length/constant_speed) #new obj1
        tempObjSeg.append(0) #new obj2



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
        tempObjSeg.append(length/5.14) #new obj1
        tempObjSeg.append(1) #new obj2


        #tempExtraPop.append(0.0); #d4
    elif segment[4]==1 and segment[1]==0:
        #straigth segment with initial speed = 0, breakaway
        tempObjSeg.append(length/constant_speed) #new obj1
        tempObjSeg.append(0) #new obj2

    elif segment[4]==3:
        tempObjSeg.append(length/constant_speed) #new obj1
        tempObjSeg.append(0) #new obj2

    else:
        tempObjSeg.append(length/constant_speed) #new obj1
        tempObjSeg.append(0) #new obj2

    #print 'tempObjSegx',tempObjSeg, constant_speed, (xnodes[segmentEdges[-1][2]][6] == 'crossing'),(xnodes[segmentEdges[-1][2]][6] == 'taxiway'),(xnodes[segmentEdges[-1][2]][6] == 'pushback'), segmentEdges[-1][2],segmentEdges[0]
    #tempObjSeg[:]=[round(o,1) for o in tempObjSeg]
    #add turns (only if starts/ends at crossing or taxiway)
    turn_ids=[]
    if xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway' or xnodes[segmentEdges[0][1]][6] == 'pushback':
        turn_len=float(segmentEdges[0][4]) #m half-turn
        turn_ids.append(segmentEdges[0][0])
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
        tempObjSeg[0]+=(turn_len/5.14)-(turn_len/constant_speed) #new obj1
        tempObjSeg[1]+=(0.5) #new obj2
        #print 'tempObjSegx1',tempObjSeg

    if xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway' or xnodes[segmentEdges[-1][2]][6] == 'pushback':
        turn_len=float(segmentEdges[-1][4]) #m half-turn
        turn_ids.append(segmentEdges[-1][0])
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
        tempObjSeg[0]+=(turn_len/5.14)-(turn_len/constant_speed) #new obj1
        tempObjSeg[1]+=(0.5) #new obj2
        #print 'tempObjSegx2',tempObjSeg

    tempObjSeg[1]=0    #single obj here, ignore obj2
    objSeg.append(tempObjSeg)
    #print 'tempObjSeg',tempObjSeg
    holding_timex=-1
    holding_times=[0]
    holding_time=0
    t_start=startTime
    #print 't_start', t_start
    t_end=startTime
    #print '1t_start,t_end', t_start, t_end
    validSols.append(True)
    while holding_timex<0 or validSols[-1]==False and holding_timex<3000:
        holding_timex=max((holding_timex,0))
        holding_timex+= max(holding_times)
        #print segment
        #if holding_timex>0:
            #print 'x', 'holding_time', holding_timex, holding_times
        t_start+=holding_timex
        #print 't_start', t_start
        t_end+=holding_timex
        #print 't_start,t_end', t_start, t_end
        holding_times=[0]

        for edge_index,edge in enumerate(segmentEdges):

            if edge_index==0 and (xnodes[segmentEdges[0][1]][6] == 'crossing' or xnodes[segmentEdges[0][1]][6] == 'taxiway' or xnodes[segmentEdges[0][1]][6] == 'pushback'):
                #print 'adding turn1', t_end, t_end+turn_len/5.14, edge
                turn_len=float(segmentEdges[0][4]) #m half-turn
                t_end+=turn_len/5.14
                startTime+=turn_len/5.14


            elif edge_index==len(segmentEdges)-1 and (xnodes[segmentEdges[-1][2]][6] == 'crossing' or xnodes[segmentEdges[-1][2]][6] == 'taxiway' or xnodes[segmentEdges[-1][2]][6] == 'pushback'):
                #print 'adding turn2', t_end, t_end+turn_len/5.14, edge
                turn_len=float(segmentEdges[-1][4]) #m half-turn
                t_end+=turn_len/5.14
            else:

                #//% calculate the time needed for the current edges


                t = float(edge[4])/constant_speed

                t_end+=t

            #print 't', t_start, t_end, startTime,float(edge[4]),constant_speed
            if t_start>t_end:
                print(t_start, t_end, startTime,t)
                raise ValueError('t_start>t_end')
            if holding_timex==0:
                edgeTimes[edge[0]].append([t_start,t_end])
            else:
                edgeTimes[edge[0]][-1]=[t_start,t_end]
            timeWindow = G[edge[1]][edge[2]]['tw']
            valid=False
            for tw in timeWindow:
                #print 'tw',t_start,tw[0] , t_end,tw[1]
                if tw[0]>=t_start and abs(tw[1]-tw[0])>=abs(t_end-t_start):
                    holding_time = abs(tw[0]-t_start)
                if t_start>=tw[0] and t_end<=tw[1]:
                    valid=True

                    holding_time=0
                    break


            if edge[0] in pathEdges and valid==False:
                print('twedge', edge, t_start, t_end, timeWindow, solCounter, valid)
                #print 'holding_time', holding_time
            if holding_time > 0:
                #print 'holding_time', holding_time
                holding_times.append(holding_time+0.1)
            
                #t_start=t_start+holding_time
                #t_end=t_end+holding_time
                #edgeTimes[edge[0]].append([t_start,t_end])
                #validSols[-1]=True
                
            t_start=t_end
            if valid==False:
                validSols[-1]=False
                #if holding_enabled==False:
                    #break
        if max(holding_times)==0:
            #tws for all edges are valid    
            validSols[-1]=True
            #break                
        if holding_enabled == False:
            break
    if holding_timex>0:
        print('holding_timex', holding_timex)
        if weightClass=='medium':
            idleFuel = 0.1524
            breakaway_fuel = 3.92-0.46 #difference between 5.14 and starting from 0 for a 14m segment
            breakaway_time = 5.35-2.73
            
        elif weightClass=='heavy':
            idleFuel=0.3266
            breakaway_fuel = 11.14-2.97 #difference between 5.14 and starting from 0
            breakaway_time = 5.35-2.44                
        objSeg[-1][0]+=holding_timex
        #objSeg[-1][1]+=(idleFuel*holding_timex)+breakaway_fuel
    #print 'd objSeg', segment, objSeg

    
        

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

#import networkx as nx
#from gm_parse import gm_parser
#angles, nodes, edges = gm_parser('./results/data/pek5.txt','./results/data/PEK5_angles.txt')
#G=nx.DiGraph()
#for edge in edges:
    #if edge[5] <> 'runway':
        ##for testing
        #if edge[0]=='2058':
            
            #G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
            #G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
        #else:
            #G.add_edge(edge[1],edge[2],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))
            #G.add_edge(edge[2],edge[1],edge_id=edge[0],c=(float(edge[4]),0),tw=[[0.0,float('inf')]],length=float(edge[4]))  
##dbase= readDbase('data/dbase_hkg_medium.txt')
#dbases={'medium':{'straight':readDbase('data/dbase_pek_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg_hold_medium.txt')}}
#dbases['heavy']={'straight':readDbase('data/dbase_pek_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')}
#cProfile.run('calculateEdgeTimes(0,[0,5.14,5.14,129.0,1,0],dbases["medium"]["straight"][129.0],"medium",[["900", "2063", "5024", "0", "128.92399038067853", "", "128.92399038067853", "C25"]],G,1)')
#cProfile.run('calculateEdgeTimes(0,[0,5.14,5.14,500.0,1,0],dbase["medium"][500.0],"medium",[[0,0,0,0,50] for i in range(10)],[[[0.0,float("inf")]]]*10)')
#objSeg,pop,extrapop,validSols= calculateEdgeTimes(0,[0,5.14,5.14,500.0,1,0],dbase[500.0],'medium',[[0,0,0,0,50] for i in range(10)],[[[0.0,float('inf')]]]*10)
#print len(objSeg), objSeg
#print extrapop
#print validSols
