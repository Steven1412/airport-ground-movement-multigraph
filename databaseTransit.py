#15.05.2018
#for speed profiles created by aircraft model
import math

def readDbaseTransit(filename1,filename2):
    file1=open(filename1, "r")
    file2=open(filename2, "r")
    dbase={}
    hashes=[]
    for line in file2:
        buf=line.split(',')
        hashes.append(buf[0])
    
    segcounter=0
    for line in file1:
        if '%' in line[0]:
            continue
        buf=line.split(',')
        #print buf
        if 'segment' in buf[0]:
            segId=int(hashes[segcounter])
            segcounter+=1
            dbase[segId]=buf[1:-1]+[[]]
        if 'obj' in buf[0]:
            dbase[segId][-1].append(buf[:-1])
        
    return dbase

def turnMat2txt(filename1,filename2):
    import scipy.io
    import csv
    turnMat = scipy.io.loadmat(filename1)
    #print turnMat['objs'][0]
    #%[turnId,initialSpeed,obj1,obj2]
    turnDict = {int(turnMat['objs'][i].tolist()[0]):turnMat['objs'][i].tolist() for i in range(len(turnMat['objs']))}
    #print turnDict
    with open(filename2, 'wb') as myfile:
        myfile.write('#%[turnId,initialSpeed,obj1,obj2]\n')
        wr = csv.writer(myfile)
        for row in turnDict:
            wr.writerow(turnDict[row])

def readTurnsTransit(filename):
    file=open(filename, "r")
    turns={}
    
    for line in file:
        if '%' in line:
            continue
        buf=line.split(',')
        turns[int(float(buf[0]))]=buf[:]
    return turns
    
        

def calculateEdgeTimesTransit(startTime,segment,dbEntry,weightClass,segmentEdges,G,multiCosts,preference,evenSelection):
    #segment=[id_seg in_sp en_sp length type holding_time]
    verbose=False
    objectives = [0,0,0]
    objSeg = []
    edgeTimes = {e[0]:[] for e in segmentEdges}
    pop = []
    extrapop = []
    length=segment[3]
    solCount=len(dbEntry)
    validSols=[]
    if segment[4]!=2: #turn
        if evenSelection==True:
            calculatedCosts=[float(dbEntry[solCounter][1])*preference[0]+float(dbEntry[solCounter][2])*preference[1]+float(dbEntry[solCounter][3])*preference[2] for solCounter in range(solCount)] 
            calculatedCostsSorted =sorted(calculatedCosts)
            solRange=[calculatedCosts.index(calculatedCostsSorted[0])]
            
            calculatedCosts2=[float(dbEntry[solCounter][1]) for solCounter in range(solCount)] 
            calculatedCosts3=[float(dbEntry[solCounter][2]) for solCounter in range(solCount)] 
            minT = calculatedCosts2.index(min(calculatedCosts2))
            minF = calculatedCosts3.index(min(calculatedCosts3))
            if minT not in solRange:
                solRange.append(minT)
            if minF not in solRange:
                solRange.append(minF)
            solIndexes = [5,2,7,1,8,3,6,4]
            for solIndex in range(multiCosts-len(solRange)):
                solRange.append(calculatedCosts.index(calculatedCostsSorted[solIndexes[solIndex]*(solCount/10)]))
            solRange=solRange[:multiCosts]
        else:
            calculatedCosts=[float(dbEntry[solCounter][1])*preference[0]+float(dbEntry[solCounter][2])*preference[1]+float(dbEntry[solCounter][3])*preference[2] for solCounter in range(solCount)] 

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
        if segment[4]!=2:
            objSeg.append([float(dbEntry[solCounter][1]),float(dbEntry[solCounter][2]),float(dbEntry[solCounter][3])])

        elif segment[4]==2:
            objSeg.append([float(dbEntry[solCounter][2]),float(dbEntry[solCounter][3]),float(dbEntry[solCounter][4])])

        if segment[4]!=2:
            validSols.append(True)
            t_start=startTime
            #print 't_start', t_start
            t_end=startTime
            t_index= dbEntry[solCounter].index(' edgeTimes')+1
            for edge_index,edge in enumerate(segmentEdges):
                if edge_index==0 and edge[5]=='gate':
                    pass
                elif t_index+edge_index>len(dbEntry[solCounter])-1:
                    t_end = t_start
                else:
                    t_end = startTime+float(dbEntry[solCounter][t_index+edge_index])
                if edge_index==len(segmentEdges)-1:
                    t_end = t_start+objSeg[-1][0]
                if verbose==True:
                    print('d',t_start, t_end)
                if t_start>t_end+1:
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
                
                t_start=t_end
        elif segment[4]==2:
            validSols.append(True)
            t_start=startTime
            #print 't_start', t_start
            t_end=startTime+float(dbEntry[solCounter][2])            
            for edge_index,edge in enumerate(segmentEdges):
                
                if edge_index==len(segmentEdges)-1:
                    t_end = t_start+ objSeg[-1][0]
                if verbose==True:
                    print('d',t_start, t_end)
                if t_start>t_end:
                    print(t_start, t_end, startTime,t1,t2,t3,t)
                    raise ValueError('t_start>t_end')                
                edgeTimes[edge[0]].append([t_start,t_end])
                timeWindow = G[edge[1]][edge[2]]['tw']
                #print 'xxx', edge, G[edge[1]][edge[2]]['tw']
                valid=False
                for tw in timeWindow:
                    #print 'tw', tw
                    if t_start>=tw[0] and t_end<=tw[1]:
                        valid=True
                        break
                        
                if valid==False:
                    validSols[-1]=False
                    
    return objSeg,pop,extrapop, validSols, edgeTimes    
def main():
    
    #print readDbaseTransit('segmentsRepaired.dat')
    #turnMat2txt('turns.mat','turns.txt')
    #print readTurnsTransit('turns.txt')
    dbase = readDbaseTransit('./results/data/transit/segmentsRepaired.dat','./results/data/transit/segmentsOut.txt')
    #print 'dbase', dbase
    turns = readTurnsTransit('./results/data/transit/turnsDbase3.txt')
    #print turns
    startTime=10
    segment=[0,0,0,0,2]
    dbEntry=[turns[20001]]
    #dbEntry=dbase[7000118781952885386][5]
    #print dbase[7000118781952885386]
    #print dbEntry
    #print calculateEdgeTimesTransit(startTime,segment,dbEntry,0,[[i] for i in range(6)],0,2,[0,1],False)

if __name__ == "__main__":
   main()
