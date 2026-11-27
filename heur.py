#15.9.2017
import csv
import networkx as nx
from gm_parse import gm_parser
from gm_parse import gm_parser2
from landmarks import turnParser
from database import readDbase
from database import calculateTurnFuel


def writeDict(name,dictionary):
    w = open(name,'w')
    w.write('1st row endNodes (runways, gates), 2nd row all nodes, from 3rd row {endNode:{node:objs_vector}}, number of objs:2\n')
    for key in dictionary:
        w.write(key+',')
    w.write('\n')
    for key in dictionary:
        #print dictionary[key]
        for key2 in dictionary[key]:
            #print 'c',key2
            w.write(key2+',')
        break
    w.write('\n')
    for key in dictionary:
        for key2 in dictionary[key]:
            for val in dictionary[key][key2]:
                w.write(str(val)+',')
        w.write('\n')
    
    w.close()
    #for key, val in dictionary.items():
        #print key, val
        #w.writerow([key]+[val[k] for k in val])
        
def readDict(name):
    dictionary = {}
    for i,line in enumerate(open(name)):
        if i==0:
            continue
        elif i==1:
            for key in line.split(',')[:-1]:
                dictionary[key]={}
                keys=line.split(',')[:-1]
        elif i==2:
            
            allNodes=line.split(',')[:-1]
            for key in keys:
                for key2 in allNodes:
                    dictionary[key][key2]=[]
        else:
            vals = line.split(',')[:-1]
            
            keyId=i-3
            key2Id=0
            for j,val in enumerate(vals):
                dictionary[keys[keyId]][allNodes[key2Id]].append(float(val))
                if j%2==1:
                    key2Id+=1

    return dictionary

def write():
    #angles, nodes, edges = gm_parser('data/hkg.out','data/hkg_angles.txt')
    angles, nodes, edges = gm_parser('./results/data/doh.txt','./results/data/PEK5_angles.txt')
    #_, _, _, aircrafts = gm_parser2('hkg_17_jan_2017_11.acr','')
    
    #turns=turnParser('data/hkg_turns.txt')
    ##dbase= readDbase('data/dbase_hkg_medium.txt')
    #dbases={'medium':{'straight':readDbase('data/dbase_hkg_medium.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_medium.txt'),'hold':readDbase('data/dbase_hkg_hold_medium.txt')}}
    #dbases['heavy']={'straight':readDbase('data/dbase_hkg_heavy.txt'),'breakaway':readDbase('data/dbase_hkg_breakaway_heavy.txt'),'hold':readDbase('data/dbase_hkg_hold_heavy.txt')}
    edges2=[e for e in edges if e[5]!='runway']
    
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
                
    

    
    exitNodes = [n for n in nodes if (n[6]=='gate' or n[6]=='runway') and n[0] in G.nodes()]
    H={endNode[0]:{} for endNode in exitNodes}
    print('exitNodes',len(exitNodes))
    for i,endNode in enumerate(exitNodes[:]):
        if endNode[0] not in G.nodes():
            continue
        print('node', i, 'of', len(exitNodes))
        for node in G.nodes():
            length=nx.shortest_path_length(G,source=node,target=endNode[0],weight='length')
            
            #H[node[0]]=(0,0)
            H[endNode[0]][node]=(calculateTurnFuel(length,'medium')[0],calculateTurnFuel(length,'medium')[1])
            
    writeDict('heur_doh.csv',H)
            
#print readDict('heur.csv')
def main():
    
    write()

if __name__ == "__main__":
   main()