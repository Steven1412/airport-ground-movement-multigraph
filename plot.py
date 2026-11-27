#14.9.2017
from reportlab.graphics.shapes import *
from reportlab.graphics.shapes import Circle
from reportlab.lib import colors
from reportlab.graphics import renderPDF
from reportlab.graphics import renderPM

def plot_SG(nodes,edges,SG):
    xnodes={}
    for node in nodes:
        xnodes[node[0]] = node
        

    def get_edge(x):
        for edge in edges:
            if (edge[0] == x):
                return edge
            
    kreslenie = Drawing(4800, 3800)
    runways= [[xnodes['1930'],xnodes['1929']],[xnodes['1952'],xnodes['1961']]]

    for index,runway in enumerate(runways):
        
        node1=runway[0]
        node2=runway[1]

        x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
        x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
        y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300
        colour = colors.darkgrey
        edge_line = Line(x1,y1,x2,y2, strokeColor=colour, strokeWidth=40)
        
        kreslenie.add(edge_line)
    #for edge_pair in angles:
    #    node1=xnodes[edge_pair[2]]
    #    node2=xnodes[edge_pair[3]]
    #    x1 = (float(node1[1])/1000-460)*1000-3200#(10+float(node1[1])/1000-557)*1000+200
    #    y1 = (float(node1[2])/1000-4430)*1000-3400#(-5000+float(node1[2])/1000-911)*1000+300
    #    x2 = (float(node2[1])/1000-460)*1000-3200#(10+float(node2[1])/1000-557)*1000+200
    #    y2 = (float(node2[2])/1000-4430)*1000-3400#(-5000+float(node2[2])/1000-911)*1000+300
    #    node3=xnodes[edge_pair[4]]
    #    node4=xnodes[edge_pair[5]]
    #    x3 = (float(node3[1])/1000-460)*1000-3200#(10+float(node1[1])/1000-557)*1000+200
    #    y3 = (float(node3[2])/1000-4430)*1000-3400#(-5000+float(node1[2])/1000-911)*1000+300
    #    x4 = (float(node4[1])/1000-460)*1000-3200#(10+float(node2[1])/1000-557)*1000+200
    #    y4 = (float(node4[2])/1000-4430)*1000-3400#(-5000+float(node2[2])/1000-911)*1000+300
    #    if float(edge_pair[6]) >= 30:
    #        c = colors.peru
    #    else:
    #        c = colors.black
    #    edge_line = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=3)
    #    
    #    kreslenie.add(edge_line)
    #    edge_line2 = Line(x3,y3,x4,y4, strokeColor=c, strokeWidth=3)
        
    #    kreslenie.add(edge_line2)
    for i,edge in enumerate(edges):
        node1=xnodes[edge[1]]
        node2=xnodes[edge[2]]
        x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
        x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
        y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300
        #print edge, node1, node2
        #print x1, y1, x2, y2 #[r[:-1] for r in route]
    #    if (i+1) in routes[3]:
    #        stroke = 30
    #        c = colors.gray
    #        edge_line2 = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=stroke)
    #        kreslenie.add(edge_line2)
        if 'runway' in edge[5]:
            stroke = 1
        else:
            stroke = 3
    #    if i <> len(edges)-1:
    #        if get_angle(edge[0],edges[i+1][0]) > 30:
    #            c = colors.peru
    #        else:
    #            c = colors.black
        if float(edge[4])<20:
            c = colors.peru
        else:
            c = colors.black
        c = colors.black
        edge_line = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=stroke)
        
        kreslenie.add(edge_line)
        edge_id = String((x1+x2)/2,(y1+y2)/2,str(edge[0]))
        
    #    kreslenie.add(edge_id)  
    for edge in SG.edges(data=True):
        node1=xnodes[edge[0]]
        node2=xnodes[edge[1]]
        x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
        x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
        y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300

        c = colors.red
        edge_line = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=stroke)
        
        kreslenie.add(edge_line)
        edge_id = String((x1+x2)/2,(y1+y2)/2,str(edge[0]))
        
    #    kreslenie.add(edge_id)  
    for node in nodes:
        xnodes[node[0]] = node
        x = (float(node[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y = (float(node[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
    #    if node[0] in l_nodes:
    #        colour = colors.peru
    #    else:
    #        colour = colors.grey
        if node[-1] == "gate":
            colour = colors.orange
            gate_name=String(x+10,y-2,str(node[5]),fontSize=18)
            kreslenie.add(gate_name)
        elif "runway" in node[-1]:
            colour = colors.lime
        else:
            colour = colors.grey
        c = Circle(x,y,1, fillColor = colour, strokeColor=colour)
        popis_zast = String(x-6,y-2,str(node[0]),fontSize=18)
        kreslenie.add(c)
        kreslenie.add(popis_zast)
        if node[-1] == 'runway':
            kreslenie.add(popis_zast)
    renderPDF.drawToFile(kreslenie, "hkg_network.pdf", '')
    print('end')

def plot_route(nodes,edges,path,name):
    xnodes={}
    for node in nodes:
        xnodes[node[0]] = node
        

    def get_edge(x):
        for edge in edges:
            if (edge[0] == x):
                return edge
            
    kreslenie = Drawing(4800, 3800)
    runways= [[xnodes['1930'],xnodes['1929']],[xnodes['1952'],xnodes['1961']]]

    for index,runway in enumerate(runways):
        
        node1=runway[0]
        node2=runway[1]

        x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
        x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
        y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300
        colour = colors.darkgrey
        edge_line = Line(x1,y1,x2,y2, strokeColor=colour, strokeWidth=40)
        
        kreslenie.add(edge_line)
    #for edge_pair in angles:
    #    node1=xnodes[edge_pair[2]]
    #    node2=xnodes[edge_pair[3]]
    #    x1 = (float(node1[1])/1000-460)*1000-3200#(10+float(node1[1])/1000-557)*1000+200
    #    y1 = (float(node1[2])/1000-4430)*1000-3400#(-5000+float(node1[2])/1000-911)*1000+300
    #    x2 = (float(node2[1])/1000-460)*1000-3200#(10+float(node2[1])/1000-557)*1000+200
    #    y2 = (float(node2[2])/1000-4430)*1000-3400#(-5000+float(node2[2])/1000-911)*1000+300
    #    node3=xnodes[edge_pair[4]]
    #    node4=xnodes[edge_pair[5]]
    #    x3 = (float(node3[1])/1000-460)*1000-3200#(10+float(node1[1])/1000-557)*1000+200
    #    y3 = (float(node3[2])/1000-4430)*1000-3400#(-5000+float(node1[2])/1000-911)*1000+300
    #    x4 = (float(node4[1])/1000-460)*1000-3200#(10+float(node2[1])/1000-557)*1000+200
    #    y4 = (float(node4[2])/1000-4430)*1000-3400#(-5000+float(node2[2])/1000-911)*1000+300
    #    if float(edge_pair[6]) >= 30:
    #        c = colors.peru
    #    else:
    #        c = colors.black
    #    edge_line = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=3)
    #    
    #    kreslenie.add(edge_line)
    #    edge_line2 = Line(x3,y3,x4,y4, strokeColor=c, strokeWidth=3)
        
    #    kreslenie.add(edge_line2)
    for i,edge in enumerate(edges):
        node1=xnodes[edge[1]]
        node2=xnodes[edge[2]]
        x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
        x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
        y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300
        #print edge, node1, node2
        #print x1, y1, x2, y2 #[r[:-1] for r in route]
    #    if (i+1) in routes[3]:
    #        stroke = 30
    #        c = colors.gray
    #        edge_line2 = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=stroke)
    #        kreslenie.add(edge_line2)
        if 'runway' in edge[5]:
            stroke = 1
        else:
            stroke = 3
    #    if i <> len(edges)-1:
    #        if get_angle(edge[0],edges[i+1][0]) > 30:
    #            c = colors.peru
    #        else:
    #            c = colors.black
        if float(edge[4])<20:
            c = colors.peru
        else:
            c = colors.black
        c = colors.black
        edge_line = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=stroke)
        
        kreslenie.add(edge_line)
        edge_id = String((x1+x2)/2,(y1+y2)/2,str(edge[0]))
        
    #    kreslenie.add(edge_id)  
    for edge in path:
        node1=xnodes[edge[0]]
        node2=xnodes[edge[1]]
        x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
        x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
        y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300

        c = colors.red
        edge_line = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=stroke)
        
        kreslenie.add(edge_line)
        edge_id = String((x1+x2)/2,(y1+y2)/2,str(edge[0]))
        
    #    kreslenie.add(edge_id)  
    for node in nodes:
        xnodes[node[0]] = node
        x = (float(node[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y = (float(node[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
    #    if node[0] in l_nodes:
    #        colour = colors.peru
    #    else:
    #        colour = colors.grey
        if node[-1] == "gate":
            colour = colors.orange
            gate_name=String(x+10,y-2,str(node[5]),fontSize=18)
            kreslenie.add(gate_name)
        elif "runway" in node[-1]:
            colour = colors.lime
        else:
            colour = colors.grey
        c = Circle(x,y,1, fillColor = colour, strokeColor=colour)
        popis_zast = String(x-6,y-2,str(node[0]),fontSize=18)
        kreslenie.add(c)
        kreslenie.add(popis_zast)
        if node[-1] == 'runway':
            kreslenie.add(popis_zast)
    renderPDF.drawToFile(kreslenie, "hkg_route"+name+".pdf", '')
    print('end')
colours = [colors.blue, colors.green, colors.red,colors.orange,"green","red","yellow","black","magenta","red","green","blue","yellow","black","magenta","red","green","blue","yellow","black","magenta","red","green","blue","yellow","black","magenta"]
def plot_routes(nodes,edges,paths,name):
    xnodes={}
    for node in nodes:
        xnodes[node[0]] = node
        

    def get_edge(x):
        for edge in edges:
            if (edge[0] == x):
                return edge
            
    kreslenie = Drawing(4800, 3800)
    runways= [[xnodes['1930'],xnodes['1929']],[xnodes['1952'],xnodes['1961']]]

    for index,runway in enumerate(runways):
        
        node1=runway[0]
        node2=runway[1]

        x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
        x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
        y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300
        colour = colors.darkgrey
        edge_line = Line(x1,y1,x2,y2, strokeColor=colour, strokeWidth=40)
        
        kreslenie.add(edge_line)
    #for edge_pair in angles:
    #    node1=xnodes[edge_pair[2]]
    #    node2=xnodes[edge_pair[3]]
    #    x1 = (float(node1[1])/1000-460)*1000-3200#(10+float(node1[1])/1000-557)*1000+200
    #    y1 = (float(node1[2])/1000-4430)*1000-3400#(-5000+float(node1[2])/1000-911)*1000+300
    #    x2 = (float(node2[1])/1000-460)*1000-3200#(10+float(node2[1])/1000-557)*1000+200
    #    y2 = (float(node2[2])/1000-4430)*1000-3400#(-5000+float(node2[2])/1000-911)*1000+300
    #    node3=xnodes[edge_pair[4]]
    #    node4=xnodes[edge_pair[5]]
    #    x3 = (float(node3[1])/1000-460)*1000-3200#(10+float(node1[1])/1000-557)*1000+200
    #    y3 = (float(node3[2])/1000-4430)*1000-3400#(-5000+float(node1[2])/1000-911)*1000+300
    #    x4 = (float(node4[1])/1000-460)*1000-3200#(10+float(node2[1])/1000-557)*1000+200
    #    y4 = (float(node4[2])/1000-4430)*1000-3400#(-5000+float(node2[2])/1000-911)*1000+300
    #    if float(edge_pair[6]) >= 30:
    #        c = colors.peru
    #    else:
    #        c = colors.black
    #    edge_line = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=3)
    #    
    #    kreslenie.add(edge_line)
    #    edge_line2 = Line(x3,y3,x4,y4, strokeColor=c, strokeWidth=3)
        
    #    kreslenie.add(edge_line2)
    for i,edge in enumerate(edges):
        node1=xnodes[edge[1]]
        node2=xnodes[edge[2]]
        x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
        x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
        y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300
        #print edge, node1, node2
        #print x1, y1, x2, y2 #[r[:-1] for r in route]
    #    if (i+1) in routes[3]:
    #        stroke = 30
    #        c = colors.gray
    #        edge_line2 = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=stroke)
    #        kreslenie.add(edge_line2)
        if 'runway' in edge[5]:
            continue
        else:
            stroke = 5
    #    if i <> len(edges)-1:
    #        if get_angle(edge[0],edges[i+1][0]) > 30:
    #            c = colors.peru
    #        else:
    #            c = colors.black
        if float(edge[4])<20:
            c = colors.peru
        else:
            c = colors.black
        c = colors.black
        edge_line = Line(x1,y1,x2,y2, strokeColor=c, strokeWidth=stroke)
        
        kreslenie.add(edge_line)
        edge_id = String((x1+x2)/2,(y1+y2)/2,str(edge[0]))
        
    #    kreslenie.add(edge_id) 
    for node in nodes:
        xnodes[node[0]] = node
        x = (float(node[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
        y = (float(node[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
    #    if node[0] in l_nodes:
    #        colour = colors.peru
    #    else:
    #        colour = colors.grey
        if node[-1] == "gate":
            colour = colors.orange
            gate_name=String(x+10,y-2,str(node[5]),fontSize=18)
            #kreslenie.add(gate_name)
        elif "runway" in node[-1]:
            colour = colors.lime
        else:
            colour = colors.grey
        c = Circle(x,y,1, fillColor = colour, strokeColor=colour)
        popis_zast = String(x-6,y-2,str(node[0]),fontSize=18)
        kreslenie.add(c)
        #kreslenie.add(popis_zast)
        #if node[-1] == 'runway':
            #kreslenie.add(popis_zast)    
    for i,path in enumerate(paths):
        for edge in path:
            node1=xnodes[edge[0]]
            node2=xnodes[edge[1]]
            x1 = (float(node1[1])-790000-11000)+3000#(10+float(node1[1])/1000-557)*1000+200
            y1 = (float(node1[2])-2400000-71000)+3000#(-5000+float(node1[2])/1000-911)*1000+300
            x2 = (float(node2[1])-790000-11000)+3000#(10+float(node2[1])/1000-557)*1000+200
            y2 = (float(node2[2])-2400000-71000)+3000#(-5000+float(node2[2])/1000-911)*1000+300

            c = colors.red
            edge_line = Line(x1,y1,x2,y2, strokeColor=colours[i], strokeWidth=15)
            
            kreslenie.add(edge_line)
            edge_id = String((x1+x2)/2,(y1+y2)/2,str(edge[0]))
            
        #    kreslenie.add(edge_id)  

    renderPDF.drawToFile(kreslenie, 'hkg_routeall.pdf', '')
    renderPM.drawToFile(kreslenie, 'hkg_kroute.png', 'PNG')
    print('end')