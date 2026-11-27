#19.9.2017
#https://stackoverflow.com/questions/32791911/fast-calculation-of-pareto-front-in-python
import numpy as np
import time


def is_pareto_efficient_dumb(costs):
    """
    :param costs: An (n_points, n_costs) array
    :return: A (n_points, ) boolean array, indicating whether each point is Pareto efficient
    """
    is_efficient = np.ones(costs.shape[0], dtype = bool)
    for i, c in enumerate(costs):
        is_efficient[i] = np.all(np.any(costs>=c, axis=1))
    return is_efficient


def is_pareto_efficient(costs):
    """
    :param costs: An (n_points, n_costs) array
    :return: A (n_points, ) boolean array, indicating whether each point is Pareto efficient
    """
    is_efficient = np.ones(costs.shape[0], dtype = bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            is_efficient[is_efficient] = np.any(costs[is_efficient]<=c, axis=1)  # Remove dominated points
    return is_efficient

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
            #break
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
            if (domination(solution_x, solution_y)== True):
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

def pareto_front_np(sols):
    costs=np.array([s[2] for s in sols])
    ixs = is_pareto_efficient(costs)
    front=[c.tolist() for c in costs[ixs]]
    pareto_front=[sol for sol in sols if sol[2] in front]
    return pareto_front
#rng = np.random.RandomState(1234)
#costs = rng.rand(100, 2)
#costs_list= costs.tolist()
#costsx=np.array(costs_list)
#stime=time.time()
#for _ in range(1000):
    ##ixs = is_pareto_efficient(costsx)
    ##front=[c for c in costs[ixs]]
    ##front=global_f(costs_list)
    ##front = domination(costs_list[0],costs_list[1])
    #front=pareto_front_np(costs_list)
#etime=time.time()
#print 'elapsed time (s):', etime-stime
#print 'front',front