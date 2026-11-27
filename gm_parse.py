#26.05.2016
from datetime import datetime

def gm_parser(gmfile,gmfile_angles):
    """parsing tool from GM files to python lists"""
    file = open(gmfile,"r")

    nodes = []
    edges = []
    nodes_started = 0
    edges_started = 0
    for line in file:
        if '%SECTION%1%;Nodes;' in line:
            nodes_started = 1
        if nodes_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            nodes.append(buf[1:-1])
        if '%SECTION%1%;Edges;' in line:
            nodes_started = 0
            edges_started = 1
        if edges_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            edges.append(buf[1:-1])

    file2 = open(gmfile_angles,"r")
    angles = []
    for line in file2:
        if '#' not in line:
            buf = line.split(';')
            angles.append(buf[1:-1])
            

    return angles, nodes, edges

def gm_parser1(gmfile):
    """parsing tool from GM files to python lists"""
    file = open(gmfile,"r")

    nodes = []
    edges = []
    nodes_started = 0
    edges_started = 0
    for line in file:
        if '%SECTION%1%;Nodes;' in line:
            nodes_started = 1
        if nodes_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            nodes.append(buf[1:-1])
        if '%SECTION%1%;Edges;' in line:
            nodes_started = 0
            edges_started = 1
        if edges_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            edges.append(buf[1:-1])

 
            

    return nodes, edges
def gm_parser2(gmfile,gmfile_angles):
    """parsing tool from GM files to python lists"""
    file = open(gmfile,"r")

    nodes = []
    edges = []
    aircrafts = []
    nodes_started = 0
    edges_started = 0
    acft_started = 0
    for line in file:
        if '%SECTION%1%;Nodes;' in line:
            nodes_started = 1
            edges_started = 0
            acft_started = 0
        if nodes_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            nodes.append(buf[1:-1])
        if '%SECTION%1%;Edges;' in line:
            nodes_started = 0
            edges_started = 1
            acft_started = 0
        if edges_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf[1:-1]
            edges.append(buf[1:-1])
        if '%SECTION%1%;Aircraft;' in line:
            nodes_started = 0
            edges_started = 0
            acft_started = 1
        if acft_started ==1 and '%' not in line:
            buf = line.split(';')
            #print buf
            aircrafts.append([])
            for b in buf:
                
                if '[' in b:
                    b=b.replace("'","")
                    b_split=b[1:-1].split(',')
                    print(b_split)
                    # b_split = [float(datetime.strptime(y.strip(), "%Y-%m-%d %H:%M:%S").strftime('%s.%f')) for y in b_split if ":" in y]
                    aircrafts[-1].append([float(x) for x in b_split])
                else:
                    if b != '':
                        
                        aircrafts[-1].append(b.replace('\n',''))
            #print buf[1:-1]
            #aircrafts.append(buf[1:-1])

    angles = []
    try:
        file2 = open(gmfile_angles,"r")
    
        for line in file2:
            if '#' not in line:
                buf = line.split(';')
                angles.append(buf[1:-1])
    except:
        pass

    return angles, nodes, edges, aircrafts

def py2gm(nodes,edges):
    txt="%SECTION%1%;Nodes;\n"
    txt+="%FIELDS%;node_id;x;y;lat;lon;name;specification;\n"
    txt+="%DESRIPTION%;ID;x-coordination;y-coordination;latitude;longitude;name;{'', gate, runway, holding_point, intermediate};\n"
    
    for node in nodes:
        for n in node:
            txt+=';'+str(n)
        txt+=';\n'
    txt+="%SECTION%1%;Edges;\n"
    txt+="%FIELDS%;edge_id;start_node;end_node;directed;length;specification;traversal_time;name;\n"
    txt+="%DESCRIPTION%;ID;node_id;node_id;0 for undirected, 1 for directed;[m];{gate,runway,taxiway,taxiwayrunway,other};[s];name;\n"
    for edge in edges:
        for e in edge:
            txt+=';'+str(e)
        txt+=';\n'    
    return txt
def pyAircraft2gm(aircrafts,filename):
    f = open(filename, 'w')
    #a=';aircraft_id;type;start_node;end_node;start_time;end_time;speed_ideal;predicted_time;predicted_time_isolated;routes;weight_class;speed_profile;\n'
    a='%SECTION%1%;Aircraft;\n%FIELDS%;aircraft_id;type;start_node;end_node;start_time;end_time;appearance_time;speed_min;speed_ideal;speed_max;sid_route;take-off_speed_group;weight_class;speed_profile;\n'
    f.writelines(a)
    for acr_index,acr in enumerate(aircrafts):
        
        
        line = ';'+str(acr[0])+';'+str(acr[1])+';'+str(acr[2])+';'+str(acr[3])+';'+'['+str(acr[4][0])+','+str(acr[4][1])+','+str(acr[4][2])+']'+';'+'['+str(acr[5][0])+','+str(acr[5][1])+','+str(acr[5][2])+']'+';'
        for x in range(6,len(acr)):
            line = line + str(acr[x]) + ';'
        line+='\n'
        f.writelines(line)
    f.close()   
#angles, nodes, edges = gm_parser('gm_tools_1beta3/PEK5.txt','gm_tools_1beta3/PEK5_angles.txt')
#print 'angles = ['
#for n in angles:
#    print n
#print ']'
#print 'nodes = ['
#for n in nodes:
#    print n
#print ']'
#print 'edges = ['
#for n in edges:
#    print n
#print ']'
import ast
def read_paths(filename):
    paths=[]
    sequence=[]
    routes={}
    route_edges={}
    start_times={}

    for index,line in enumerate(open(filename)):
        if 'Scheduling aircraft' in line:
            buf=line.split(' ')
            ac_id=buf[4]
            sequence.append(ac_id)
            #print 'id', ac_id
            
        if 'path [' in line:
            path=ast.literal_eval(line[5:])
            paths.append(path)
            
        if 'reserving path with cost' in line:
            i1=line.find("(")
            i2=line.find(")")
            buf=line[i1+1:i2].split(",")
            #print 'buf', buf
            cost=[float(c) for c in buf]
            for path in paths:
                c=path[-1][2]['c']
                #print c, cost
                if c[0] == cost[0] and c[1]==cost[1]:
                    #print 'found'
                    routes[ac_id]=path
                    pathEdges2=[]
                    for seg in path:
                
                        for e in seg[2]['et']:
                            pathEdges2.append([e,seg[2]['et'][e][0][0],seg[2]['et'][e][0][1]])
                    pathEdges2.sort(key= lambda x: x[1])  
                    route_edges[ac_id]=pathEdges2
    return sequence, routes, route_edges
