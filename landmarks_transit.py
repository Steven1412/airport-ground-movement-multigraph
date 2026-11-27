#23.4.2018
import math
from gm_parse import gm_parser1
from gm_parse import py2gm
#from sets import Set

forbiddenTurns = [
[537,538],
[539,221],

[540,312],
[216,535],
[541,184],
[176,534],
[213,174],
[523,169],
[544,188],
[10,532],
[20,525],
[20,526],
[246,506],
[508,49],
[341,513],
[519,69],
[516,68],
[110,502],
[496,97],
[499,99],
[267,266],
[505,503],
[50,509],
[348,517],
[515,516],
[542,224],
[533,527]
]

rwyHoldEdges=[6,532,526,525,522,207,507,509,511,515,516,72,196,317,547,230,313,538,216,549,213,523,165]
rwy_hold=[425,163,437,436,431,327,414,95,306,397,403,319,407,286]+[297,387,248,247,321,391,302,254]
def turnParser_transit(gmfile):
    """parsing tool from GM files to python lists"""
    file = open(gmfile,"r")

    turnNodes = []
    newEdges = []
    turns = []
    nodes_started = 0
    edges_started = 0
    turns_started = 0
    for line in file:
        if '%SECTION%1%;newTurnPoints;' in line:
            nodes_started = 1
        if nodes_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            turnNodes.append(buf[1:-1])
        if '%SECTION%1%;newEdges;' in line:
            nodes_started = 0
            edges_started = 1
        if edges_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            newEdges.append(buf[1:-1])
        if '%SECTION%1%;newTurns;' in line:
            turns_started = 1
            edges_started = 0
        if turns_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            if ',' in buf[-2]:
                buf[-2] = buf[-2].split(',')
                buf[-2][0]=buf[-2][0].replace('(','')
                buf[-2][0]=buf[-2][0].replace("'",'')
                buf[-2][1]=buf[-2][1].replace("'",'')
                buf[-2][2]=buf[-2][2].replace(')','')
                buf[-2][2]=buf[-2][2].replace("'",'')
                buf[-2] = (str(int(buf[-2][0])),str(int(buf[-2][1])),str(int(buf[-2][2])))
                #turns.append(buf2)
                #print buf2
            #else:
            turns.append(buf[1:-1])            

 
            
    newEdges.remove([])
    turnNodes.remove([])
    return turnNodes, newEdges, turns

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

def expandSegments_transit(startingEdge,nodes,edges,turns,edgeSuccessors):
    def isTurn(turns,turn):
        #print 'turn', turn, (turn[2],turn[1],turn[0]),(turn in turns),(turn[2],turn[1],turn[0]) in turns, turns
        if turn in turns or (turn[2],turn[1],turn[0]) in turns:
            return True
        else:
            return False
    
        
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
    #
    def get_edge(x):
        for edge in edges:
            if (edge[0] == x):
                return edge
    def get_angle(x,y):

        edge1 = get_edge(x)
        edge2 = get_edge(y)
        if xnodes[edge1[1]] != xnodes[edge2[1]] and xnodes[edge1[1]] != xnodes[edge2[2]]:
            node1 = xnodes[edge1[1]]
            node2 = xnodes[edge1[2]]
        else:
            node1 = xnodes[edge1[2]]
            node2 = xnodes[edge1[1]]

        node3 = xnodes[edge2[1]]
        if node3 == node1 or node3 == node2:
            node3 = xnodes[edge2[2]]
    ##    print node1, node2, node3
        return angle(node1[1],node1[2],node2[1],node2[2],node3[1],node3[2])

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
            if edge[2] in edge2[1:3]:
                if edge2[0] not in examined:
    #                print 'succ', edge, edge2
                    if edge[2]==edge2[1]:
                        successors2.append([edge2[0], edge2[1], edge2[2]]+edge2[3:])
                    else:
                        if edge2[3]!='1':
                            successors2.append([edge2[0], edge2[2], edge2[1]]+edge2[3:])
        #if successors!=successors2:
            #print 'exception', edge, successors, successors2
        return successors2

    def expandSegment(edge, examined = [], result = [], buf=[]):
        examined.append(edge[0])
        #print 'result', result, 'examined', examined
        #print 'successors', edge, successor(edge, edgeSuccessors,examined)
        successors=successor(edge,edgeSuccessors, examined)
        if len(successors)==0:
            #deadend, end segment
            result.append([edge])
        node = edge[1]
        centre_node = edge[2]
        for succ in successors:
            #print 'succ', edge, succ
            forward_node = succ[2]
            parentEdge=[-1]
            if edge[5]=='newLonger':
                parentEdge = xedges[edge[6]]
                if edge[2] == parentEdge[1]:
                    node = parentEdge[2]
                    centre_node = parentEdge[1]
                else:
                    node = parentEdge[1]
                    centre_node = parentEdge[2]                    
                
                #centre_node = edge[1]
                #node = edge[2]
            if succ[5]=='newLonger':
                parentEdge = xedges[succ[6]]
                if succ[1] == parentEdge[1]:
                    forward_node = parentEdge[2]
                    centre_node = parentEdge[1]
                else:
                    forward_node = parentEdge[1]
                    centre_node = parentEdge[2]   
            if edge[5]=='newShorter':
                parentEdge = xedges[edge[6]]
                if edge[1] in parentEdge[1:3]:
                    #traversing from node via 10000 to centre_node
                    if edge[1]==parentEdge[1]:
                        node = parentEdge[1]
                        centre_node = parentEdge[2]
                    else:
                        node=parentEdge[2]
                        centre_node = parentEdge[1]
                else:
                    #traversing from 10000 to centre_node
                    if edge[2]==parentEdge[1]:
                        node = parentEdge[2]
                        centre_node = parentEdge[1]
                    else:
                        node=parentEdge[1]
                        centre_node = parentEdge[2]  
            if succ[5]=='newShorter':
                parentEdge = xedges[succ[6]]
                if succ[1] in parentEdge[1:3]:
                    #traversing from node via 10000 to centre_node
                    if succ[1]==parentEdge[1]:
                        centre_node = parentEdge[1]
                        forward_node = parentEdge[2]
                    else:
                        centre_node=parentEdge[2]
                        forward_node = parentEdge[1]
                else:
                    #traversing from 10000 to centre_node
                    if succ[2]==parentEdge[1]:
                        centre_node = parentEdge[2]
                        forward_node = parentEdge[1]
                    else:
                        centre_node=parentEdge[1]
                        forward_node = parentEdge[2]  
            #print 'nodes', node, centre_node, forward_node
            if (edge[5] in ('newShorter','newLonger','newConnect') and succ[5] in ('newShorter','newLonger','newConnect')):
                if edge[6]==succ[6]:
                    #same parentEdge
                    continue   
                #forward_node=succ[1]
                #centre_node=succ[2]
            #print 'angle',edge, succ, isTurn(turns,(node,centre_node,forward_node)),angle(xnodes[node][1], xnodes[node][2], xnodes[centre_node][1], xnodes[centre_node][2], xnodes[forward_node][1], xnodes[forward_node][2]), node, centre_node, forward_node
            #print (int(edge[0]) in rwyHoldEdges or int(parentEdge[0]) in rwyHoldEdges), int(edge[2]) in rwy_hold
            if (int(edge[0]) in rwyHoldEdges or int(parentEdge[0]) in rwyHoldEdges) and int(edge[2]) in rwy_hold:
                #print 'hold', edge, succ
                result.append([edge,succ])
                continue            
            if (edge[5]!='newLonger' or succ[5]!='newLonger') and (edge[5]!='turn' and succ[5]!='turn'):
                if (isTurn(turns,(node,centre_node,forward_node))==True) or (angle(xnodes[node][1], xnodes[node][2], xnodes[centre_node][1], xnodes[centre_node][2], xnodes[forward_node][1], xnodes[forward_node][2])>30 and succ[5]=='newShorter') or (angle(xnodes[node][1], xnodes[node][2], xnodes[centre_node][1], xnodes[centre_node][2], xnodes[forward_node][1], xnodes[forward_node][2])>30 and edge[5]=='newShorter') or (edge[5]=='newLonger' and angle(xnodes[node][1], xnodes[node][2], xnodes[centre_node][1], xnodes[centre_node][2], xnodes[forward_node][1], xnodes[forward_node][2])>90) or (succ[5]=='newLonger' and angle(xnodes[node][1], xnodes[node][2], xnodes[centre_node][1], xnodes[centre_node][2], xnodes[forward_node][1], xnodes[forward_node][2])>90):
                    #print 'x'
                    continue
                
            if (isTurn(turns,(node,centre_node,forward_node))==False) and succ not in examined and ([int(edge[0]),int(succ[0])] not in forbiddenTurns and [int(succ[0]),int(edge[0])] not in forbiddenTurns) and succ[5]!='turn':
                #print 'not_turn', edge, succ
                buf.append([edge,succ])
                #print 'buf', buf
                
                expandSegment(succ, examined, result,buf)
            elif succ not in examined and succ[5]=='turn':
                #print 'turn', edge, succ, isTurn(turns,(node,centre_node,forward_node))
                #print 'tbuf', buf
                result.append([edge,succ])



                
        return result, buf
    def route(input, start, end, output=[]):
        #print 'start', start, 'end', end
        if start==end:
            #print 'start==end'
            #print 'output', output
            return output
        else:
            for pred in input:
                #print 'pred', pred, start, end
                if pred[1]==end:
                    predecessor=pred[0]
            output.append(predecessor)
            route(input,start,predecessor,output)
        #output.reverse()
        return output

    edges[:]=[e for e in edges if e[5]!='runway']    

    xnodes={}
    for node in nodes:
        xnodes[node[0]] = node
    xedges={}
    for edge in edges:
        xedges[edge[0]] = edge

 
    landmark_edges = []
    




    routes = []
    lengths = []

    
    #edge0x = [edgex[0], edgex[2], edgex[1], edgex[3], edgex[4], edgex[5]]
    #edge1x=xedges['1922']
    #routes0 = route(straight(edge0x,examined = [], result = []), edge0x, output=[[edge0x]])
    #print 'edge0', edge0x
    #print 'routes0', routes0
    
    #check for turn
    if startingEdge[5]=='turn':
        return [[startingEdge]]
    segments,buff=expandSegment(startingEdge,examined = [], result = [],buf=[startingEdge])
    #check if this is a deadend gate
    if len(segments)==0 or startingEdge[5]=='gate':
        return [[startingEdge]]    
    #print 'straight', segments
    #print 'buff', buff
    #for segment in segments:
        #print segment, segment[0], segment[-1], sum([float(e[4]) for e in segment])
    reversed_segments =[]
    for seg in segments:
        s=route(buff,startingEdge,seg[0],output=[seg[0]])
        s.reverse()
        #if s[-1][5] != 'taxiway'
        if s not in reversed_segments:
            reversed_segments.append(s)
        #print 'x',edgex, seg[0], s
        #print 'starts', s[0], 'ends', s[-1], 'len', sum([float(e[4]) for e in s])
    return reversed_segments

def writeSegments_transit(nodes,edges,turns,edgeSuccessors):
    xnodes={}
    for node in nodes:
        xnodes[node[0]] = node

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
            if edge[2] in edge2[1:3]:
                if edge2[0] not in examined:
    #                print 'succ', edge, edge2
                    if edge[2]==edge2[1]:
                        successors2.append([edge2[0], edge2[1], edge2[2]]+edge2[3:])
                    else:
                        if edge2[3]!='1':
                            successors2.append([edge2[0], edge2[2], edge2[1]]+edge2[3:])
        #if successors!=successors2:
            #print 'exception', edge, successors, successors2
        return successors2
    xnodes={n[0]:n for n in nodes}
    segmentsDict={}
    pushbackNodes = []
    for edge in edges:
        if edge[5] =='gate':
            if xnodes[edge[1]][6]!='gate':
                pushbackNodes.append(edge[1])
            if xnodes[edge[2]][6]!='gate':
                pushbackNodes.append(edge[2])                
    for edge in edges:
        if edge[5] =='gate' or edge[5]=='turn' or int(edge[1]) in rwy_hold or int(edge[2]) in rwy_hold or (edge[1] in pushbackNodes or edge[2] in pushbackNodes) or edge[5]=='newLonger' or edge[5]=='newShorter':
            segments1=expandSegments_transit(edge,nodes,edges,turns,edgeSuccessors)
            edgex=[edge[0], edge[2], edge[1]]+edge[3:]
            segments2=expandSegments_transit(edgex,nodes,edges,turns,edgeSuccessors)
            #segments.extend(segments1)
            #segments.extend(segments2)
            segmentsDict[edge[0]]={}
            #by forward node, i.e. 2nd one
            segmentsDict[edge[0]][edge[2]]=segments1
            segmentsDict[edge[0]][edge[1]]=segments2
            continue
        for succ in successor(edge,edgeSuccessors, []):
            #print 'suc', succ,get_angle(edge[0],succ[0])
            if succ[5]=='turn':
                #print 'succ', edge,succ
                segments1=expandSegments_transit(edge,nodes,edges,turns,edgeSuccessors)
                edgex=[edge[0], edge[2], edge[1]]+edge[3:]
                segments2=expandSegments_transit(edgex,nodes,edges,turns,edgeSuccessors)
                #segments.extend(segments1)
                #segments.extend(segments2)
                segmentsDict[edge[0]]={}
                #by forward node, i.e. 2nd one
                segmentsDict[edge[0]][edge[2]]=segments1
                segmentsDict[edge[0]][edge[1]]=segments2

                
    #print 'segments', len(segmentsDict)
    return segmentsDict

def main():
    
    turnNodes, newEdges, turns=turnParser_transit('./results/data/transit/turns6.txt')

    #print newEdges
    #print turnNodes
    nodes, edges = gm_parser1('./results/data/transit/man2.txt')
    #edges.extend(newEdges)
    #print 'newEdges'
    #for e in newEdges:
        #print e
    edges2=[e for e in edges+newEdges+turns if e[5]!='runway']
    #print 'edges2'
    #for e in edges2:
        #if int(e[1]) in rwy_hold or int(e[2]) in rwy_hold:
            #print e    
    #print turns
    edgeSuccessors=buildEdgeSuccessors(edges2)  
    turns_flat = set([turn[8] for turn in turns])
    #print edgeSuccessors
    xedges={}
    for edge in edges2:
        xedges[edge[0]] = edge
    edgex=xedges['10063']
    #print edgex
    edgex=[edgex[0], edgex[2], edgex[1]]+edgex[3:]

    segs= expandSegments_transit(edgex,nodes+turnNodes,edges2,turns_flat,edgeSuccessors)#, len(expandSegments_transit(edgex,nodes,edges,turns_flat,edgeSuccessors))
    for seg in segs:
        print(seg)
    #print writeSegments_transit(nodes+turnNodes,edges2,turns_flat,edgeSuccessors)

if __name__ == "__main__":
   main()
