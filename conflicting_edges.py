#8.9.2017
#from LatLon import LatLon
def calculateConflictingEdges(nodes,edges,max_spacing=200):
    """for longitudinal spacing refer to A-SMGCS Manual Section 4.5.4, e.g. for 2 aircraft trailing at 30 kts is 200 m"""
    xnodes={}
    for node in nodes:
        xnodes[node[0]] = node
    
    outFile = open('doh_conflicting_edges.txt','w')
    outFile.write('#edgeId;conflictingEdgeId,distance;conflictingEdgeId2,distance2\n')
    for edge1 in edges:
        conflicting_edges=[]
        outFile.write(str(edge1[0])+';')
        for edge2 in edges:
            if edge1==edge2:
                continue
            distance=[]
            node1 = LatLon(float(xnodes[edge1[1]][3]),float(xnodes[edge1[1]][4]))
            node2 = LatLon(float(xnodes[edge2[1]][3]),float(xnodes[edge2[1]][4]))

            distance.append(node1.distance(node2)*1000)
            
            node1 = LatLon(float(xnodes[edge1[2]][3]),float(xnodes[edge1[2]][4]))
            node2 = LatLon(float(xnodes[edge2[1]][3]),float(xnodes[edge2[1]][4]))

            distance.append(node1.distance(node2)*1000)
            
            node1 = LatLon(float(xnodes[edge1[1]][3]),float(xnodes[edge1[1]][4]))
            node2 = LatLon(float(xnodes[edge2[2]][3]),float(xnodes[edge2[2]][4]))

            distance.append(node1.distance(node2)*1000)
            
            node1 = LatLon(float(xnodes[edge1[2]][3]),float(xnodes[edge1[2]][4]))
            node2 = LatLon(float(xnodes[edge2[2]][3]),float(xnodes[edge2[2]][4]))

            distance.append(node1.distance(node2)*1000)
            
            if min(distance)<max_spacing:
                conflicting_edges.append((edge2[0],min(distance)))
        conflicting_edges.sort(key=lambda x: x[1])
        print(edge1[0], 'conflicting_edges', conflicting_edges)
        for i,ce in enumerate(conflicting_edges):
            if i ==len(conflicting_edges)-1:
                outFile.write(str(ce[0])+','+str(ce[1]))
            else:
                outFile.write(str(ce[0])+','+str(ce[1])+';')
        outFile.write('\n')
    outFile.close()   

def readConflictingEdges(filename):
    conflicting_edges={}
    for i,line in enumerate(open(filename)):
        if i==0:
            continue
        buf=line[:-1].split(';')
        conflicting_edges[buf[0]]={}
        for edgeBuf in buf[1:]:
            buf2=edgeBuf.split(',')
            #print buf2
            conflicting_edges[buf[0]][buf2[0]]=float(buf2[1])
    #print conflicting_edges
    return conflicting_edges
    
def main():
    from gm_parse import gm_parser
    angles, nodes, edges = gm_parser('./results/data/doh.txt','./results/data/PEK5_angles.txt')
    edges2=[e for e in edges if e[5]!='runway']
    print("4052" in [e[0] for e in edges2])
    calculateConflictingEdges(nodes,edges2)
    readConflictingEdges('doh_conflicting_edges.txt')

if __name__ == "__main__":
   main()
