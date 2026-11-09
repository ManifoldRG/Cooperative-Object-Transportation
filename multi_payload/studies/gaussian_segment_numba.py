"""Serial segment-aware Gaussian projections; no parallelism or fastmath."""
import math
import numpy as np
from numba import njit
from gaussian_numba import project_block


@njit(cache=True)
def closest(x,j,l,k):
    a=x[j,k]-x[l,k]
    e=x[j,k+1]-x[l,k+1]-a
    ee=np.dot(e,e)
    s=max(0.,min(1.,-np.dot(a,e)/ee)) if ee>0 else 0.
    c=a+s*e
    return math.sqrt(np.dot(c,c)),s,c,e


@njit(cache=True,inline='always')
def closest_scalar(x,j,l,k):
    ax=x[j,k,0]-x[l,k,0];ay=x[j,k,1]-x[l,k,1];az=x[j,k,2]-x[l,k,2]
    ex=x[j,k+1,0]-x[l,k+1,0]-ax
    ey=x[j,k+1,1]-x[l,k+1,1]-ay
    ez=x[j,k+1,2]-x[l,k+1,2]-az
    ee=ex*ex+ey*ey+ez*ez
    s=max(0.,min(1.,-(ax*ex+ay*ey+az*ez)/ee)) if ee>0. else 0.
    cx=ax+s*ex;cy=ay+s*ey;cz=az+s*ez
    return math.sqrt(cx*cx+cy*cy+cz*cz),s,cx,cy,cz,ex,ey,ez


@njit(cache=True)
def normal(c,e,distance):
    length=math.sqrt(np.dot(e,e))
    if distance>32*np.finfo(np.float64).eps*max(1.,length):
        return c/distance
    if length>0:
        tangent=e/length
        axis=np.zeros(3)
        axis[np.argmin(np.abs(tangent))]=1.
        side=np.cross(tangent,axis)
        return side/math.sqrt(np.dot(side,side))
    return np.array([1.,0.,0.])


@njit(cache=True)
def project_segments_block(x,pairs,node_targets,segment_targets,mass,basis,begin,end):
    N=x.shape[1]-1
    for index in range(begin,end):
        # Every later pair sees earlier node AND segment corrections.
        project_block(x,pairs,node_targets,mass,index,index+1)
        j,l=pairs[index,0],pairs[index,1]
        best=-1
        worst=0.
        for k in range(N):
            distance,s,cx,cy,cz,ex,ey,ez=closest_scalar(x,j,l,k)
            need=segment_targets[index,k]-distance
            if need>worst:
                worst=need;best=k
        if best<0:
            continue
        distance,s,cx,cy,cz,ex,ey,ez=closest_scalar(x,j,l,best)
        c=np.array([cx,cy,cz]);e=np.array([ex,ey,ez])
        g=normal(c,e,distance)
        h=(1-s)*basis[:,best]+s*basis[:,best+1]
        q=(1-s)*h[best]+s*h[best+1]
        # q=0 means the closest point cannot be moved through free nodes.
        # Leave it for the global certificate to reject; never move pins.
        if q<=0:
            continue
        wj=mass[l]/(mass[j]+mass[l])
        wl=mass[j]/(mass[j]+mass[l])
        for k in range(2,N):
            amplitude=worst*h[k]/q
            for c in range(3):
                x[j,k,c]+=wj*amplitude*g[c]
                x[l,k,c]-=wl*amplitude*g[c]


@njit(cache=True)
def measure_block(x,pairs,node_targets,clearances,begin,end):
    N=x.shape[1]-1
    node_deficit=0.
    margin=np.inf
    for index in range(begin,end):
        j,l=pairs[index,0],pairs[index,1]
        for k in range(2,N):
            dx=x[j,k,0]-x[l,k,0];dy=x[j,k,1]-x[l,k,1];dz=x[j,k,2]-x[l,k,2]
            node_deficit=max(node_deficit,node_targets[index]-math.sqrt(dx*dx+dy*dy+dz*dz))
        for k in range(N):
            distance,s,cx,cy,cz,ex,ey,ez=closest_scalar(x,j,l,k)
            margin=min(margin,distance-clearances[index])
    return node_deficit,margin


def warmup():
    x=np.zeros((2,5,3));x[0,:,0]=[-2,-2,-1,1,2]
    x[1,:,0]=[2,2,1,-1,-2]
    pairs=np.array([[0,1]],dtype=np.int64)
    target=np.ones(1)
    project_segments_block(x,pairs,target,np.ones((1,4)),np.ones(2),np.eye(5),0,1)
    measure_block(x,pairs,target,target,0,1)
