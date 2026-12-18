"""Optional serial Numba kernels for gated tent; no fastmath or pair reordering.

Pairs must stay sequential: an earlier pair updates paths used by later pairs.
Streamed merit/certificate avoid allocating arrays of shape (pairs, nodes, 3).
"""
import math

import numpy as np
from numba import njit


@njit(cache=True, inline='always')
def geometry(X, j, l, s, cutoff=0.0):
    x = X[j, s, 0] - X[l, s, 0]
    y = X[j, s, 1] - X[l, s, 1]
    z = X[j, s, 2] - X[l, s, 2]
    ex = X[j, s+1, 0] - X[l, s+1, 0] - x
    ey = X[j, s+1, 1] - X[l, s+1, 1] - y
    ez = X[j, s+1, 2] - X[l, s+1, 2] - z
    ee = ex*ex + ey*ey + ez*ez
    a = max(0.0, min(1.0, -(x*ex + y*ey + z*ez)/ee)) if ee > cutoff else 0.0
    cx, cy, cz = x+a*ex, y+a*ey, z+a*ez
    return math.sqrt(cx*cx+cy*cy+cz*cz), a, cx, cy, cz, ex, ey, ez


@njit(cache=True, inline='always')
def normal(cx, cy, cz, ex, ey, ez):
    dist = math.sqrt(cx*cx+cy*cy+cz*cz)
    length = math.sqrt(ex*ex+ey*ey+ez*ez)
    if dist > 7.105427357601002e-15 * max(1.0, length):
        return cx/dist, cy/dist, cz/dist
    if length == 0.0:
        return .5773502691896258, .5773502691896258, .5773502691896258
    tx, ty, tz = ex/length, ey/length, ez/length
    axis = 0
    if abs(ty) < abs(tx):
        axis = 1
    if abs(tz) < (abs(tx) if axis == 0 else abs(ty)):
        axis = 2
    if axis == 0:
        sx, sy, sz = 0.0, tz, -ty
    elif axis == 1:
        sx, sy, sz = -tz, 0.0, tx
    else:
        sx, sy, sz = ty, -tx, 0.0
    sn = math.sqrt(sx*sx+sy*sy+sz*sz)
    return sx/sn, sy/sn, sz/sn


@njit(cache=True)
def sweep(X, PI, PJ, TAU, B, split, omega, FB, segment_target, G, segments):
    N = X.shape[1]-1
    count = 0
    for i in range(len(PI)):
        j, l = PI[i], PJ[i]
        worst, kw = -np.inf, 2
        nx, ny, nz = 0.0, 0.0, 0.0
        for k in range(2, N):
            x, y, z = X[j,k,0]-X[l,k,0], X[j,k,1]-X[l,k,1], X[j,k,2]-X[l,k,2]
            dist = math.sqrt(x*x+y*y+z*z)
            need = TAU[i,k-2]-dist
            if need > worst:
                worst, kw = need, k
                if dist > 0.0:
                    nx, ny, nz = x/dist, y/dist, z/dist
                else:
                    nx, ny, nz = FB[i,k-2,0], FB[i,k-2,1], FB[i,k-2,2]
        total = split[j]+split[l]
        aj, al = split[l]/total, split[j]/total
        if worst > 0.0:
            sx, sy, sz = omega*worst*nx, omega*worst*ny, omega*worst*nz
            for k in range(N+1):
                px, py, pz = B[kw,k]*sx, B[kw,k]*sy, B[kw,k]*sz
                X[j,k,0] += aj*px
                X[j,k,1] += aj*py
                X[j,k,2] += aj*pz
                X[l,k,0] -= al*px
                X[l,k,1] -= al*py
                X[l,k,2] -= al*pz
        if not segments:
            continue
        worst, sw, aw = -np.inf, 0, 0.0
        cxw, cyw, czw, exw, eyw, ezw = 0., 0., 0., 0., 0., 0.
        for s in range(N):
            dist, a, cx, cy, cz, ex, ey, ez = geometry(X,j,l,s)
            need = segment_target[i,s]-dist
            if need > worst:
                worst, sw, aw = need, s, a
                cxw, cyw, czw, exw, eyw, ezw = cx, cy, cz, ex, ey, ez
        if worst <= 0.0:
            continue
        a, b = 1.0-aw, aw
        q = a*a*G[sw,sw]+2*a*b*G[sw,sw+1]+b*b*G[sw+1,sw+1]
        if q <= 0.0:
            continue
        nx, ny, nz = normal(cxw,cyw,czw,exw,eyw,ezw)
        sx, sy, sz = omega*worst*nx, omega*worst*ny, omega*worst*nz
        for k in range(N+1):
            profile = (a*G[sw,k]+b*G[sw+1,k])/q
            px, py, pz = profile*sx, profile*sy, profile*sz
            X[j,k,0] += aj*px
            X[j,k,1] += aj*py
            X[j,k,2] += aj*pz
            X[l,k,0] -= al*px
            X[l,k,1] -= al*py
            X[l,k,2] -= al*pz
        count += 1
    return count


@njit(cache=True)
def merit(X, PI, PJ, TAU, W, target, weight, delta, segments):
    N = X.shape[1]-1
    node_phi, node_worst, seg_phi, seg_worst = 0., 0., 0., 0.
    margin = np.inf
    coincident = 0
    for i in range(len(PI)):
        j, l = PI[i], PJ[i]
        for k in range(2,N):
            x,y,z = X[j,k,0]-X[l,k,0], X[j,k,1]-X[l,k,1], X[j,k,2]-X[l,k,2]
            dist = math.sqrt(x*x+y*y+z*z)
            if dist <= 1e-6:
                coincident += 1
            v = max(0.,TAU[i,k-2]-dist)
            node_phi += W[i,k-2]*v*v
            node_worst = max(node_worst,v)
        if segments:
            for s in range(N):
                dist = geometry(X,j,l,s)[0]
                v = max(0.,target[i,s]-dist)
                seg_phi += weight[i,s]*v*v
                seg_worst = max(seg_worst,v)
                margin = min(margin,dist-delta[i])
    return node_phi,node_worst,seg_phi,seg_worst,margin,coincident


@njit(cache=True)
def pinned_unsafe(X, PI, PJ, delta, tol):
    N = X.shape[1]-1
    for i in range(len(PI)):
        j,l = PI[i],PJ[i]
        for k in (0,1,N):
            x,y,z = X[j,k,0]-X[l,k,0], X[j,k,1]-X[l,k,1], X[j,k,2]-X[l,k,2]
            if math.sqrt(x*x+y*y+z*z) < delta[i]-tol:
                return True
        if geometry(X,j,l,0)[0] < delta[i]-tol:
            return True
    return False


@njit(cache=True)
def certificate(X, PI, PJ, delta, tol):
    margin, lemma, bad = np.inf, np.inf, 0
    for i in range(len(PI)):
        j,l = PI[i],PJ[i]
        for s in range(X.shape[1]-1):
            dist, _, _, _, _, ex, ey, ez = geometry(X,j,l,s,1e-12)
            value = dist-delta[i]
            margin = min(margin,value)
            if value < -tol:
                bad += 1
            x,y,z = X[j,s,0]-X[l,s,0],X[j,s,1]-X[l,s,1],X[j,s,2]-X[l,s,2]
            a = x*x+y*y+z*z
            x,y,z = X[j,s+1,0]-X[l,s+1,0],X[j,s+1,1]-X[l,s+1,1],X[j,s+1,2]-X[l,s+1,2]
            b = x*x+y*y+z*z
            bound = math.sqrt(max(0.,min(a,b)-(ex*ex+ey*ey+ez*ez)/4.))-delta[i]
            lemma = min(lemma,bound)
    return margin,lemma,bad


# Current fixed-fraction node gate kernels; legacy kernels above remain available.
@njit(cache=True,inline='always')
def refined_geometry(X,i,j,k):
    x=X[i,k,0]-X[j,k,0];y=X[i,k,1]-X[j,k,1];z=X[i,k,2]-X[j,k,2]
    ex=X[i,k+1,0]-X[j,k+1,0]-x
    ey=X[i,k+1,1]-X[j,k+1,1]-y
    ez=X[i,k+1,2]-X[j,k+1,2]-z
    ee=ex*ex+ey*ey+ez*ez
    alpha=min(1.,max(0.,-(x*ex+y*ey+z*ez)/ee)) if ee>0 else 0.
    cx=x+alpha*ex;cy=y+alpha*ey;cz=z+alpha*ez
    return alpha,cx,cy,cz,ex,ey,ez,np.sqrt(cx*cx+cy*cy+cz*cz)


@njit(cache=True)
def refined_node_merit(X,pairs,delta,masses,G,headroom):
    phi=0.;worst=0.
    for p in range(len(pairs)):
        i,j=pairs[p];mass=masses[i]*masses[j]/(masses[i]+masses[j])
        for k in range(X.shape[1]):
            if G[k,k]<=0:continue
            x=X[i,k,0]-X[j,k,0];y=X[i,k,1]-X[j,k,1];z=X[i,k,2]-X[j,k,2]
            v=max(0.,delta[i,j]+headroom-np.sqrt(x*x+y*y+z*z))
            phi+=mass/G[k,k]*v*v;worst=max(worst,v)
    return phi,worst


@njit(cache=True)
def refined_segment_certificate(X,pairs,delta):
    margins=np.full(X.shape[1]-1,np.inf)
    for p in range(len(pairs)):
        i,j=pairs[p]
        for k in range(len(margins)):
            alpha,cx,cy,cz,ex,ey,ez,distance=refined_geometry(X,i,j,k)
            margins[k]=min(margins[k],distance-delta[i,j])
    return margins


@njit(cache=True)
def refined_averaged_direction(X,pairs,delta,masses,G,headroom):
    load=np.zeros_like(X)
    for p in range(len(pairs)):
        i,j=pairs[p];mass=masses[i]*masses[j]/(masses[i]+masses[j])
        for k in range(X.shape[1]):
            if G[k,k]<=0:continue
            x=X[i,k,0]-X[j,k,0];y=X[i,k,1]-X[j,k,1];z=X[i,k,2]-X[j,k,2]
            distance=np.sqrt(x*x+y*y+z*z);v=max(0.,delta[i,j]+headroom-distance)
            if v<=0:continue
            nx,ny,nz=(x/distance,y/distance,z/distance) if distance>0 else (1.,0.,0.)
            factor=mass/G[k,k]*v;fx=factor*nx;fy=factor*ny;fz=factor*nz
            load[i,k,0]+=fx;load[i,k,1]+=fy;load[i,k,2]+=fz
            load[j,k,0]-=fx;load[j,k,1]-=fy;load[j,k,2]-=fz
    out=np.zeros_like(X)
    for i in range(len(X)):out[i]=G@load[i]/masses[i]
    return out


@njit(cache=True)
def refined_energy(D,masses,times):
    value=0.
    for i in range(len(D)):
        for k in range(len(times)-1):
            x=D[i,k+1,0]-D[i,k,0];y=D[i,k+1,1]-D[i,k,1];z=D[i,k+1,2]-D[i,k,2]
            value+=masses[i]*(x*x+y*y+z*z)/(times[k+1]-times[k])
    return value


@njit(cache=True)
def refined_sweep(X,order,pairs,delta,masses,G,headroom,omega,segment_pushes,buffer):
    for entry in order:
        i,j=pairs[entry];wi=masses[j]/(masses[i]+masses[j]);wj=1-wi
        worst=0.;index=-1
        for k in range(X.shape[1]):
            if G[k,k]<=0:continue
            x=X[i,k,0]-X[j,k,0];y=X[i,k,1]-X[j,k,1];z=X[i,k,2]-X[j,k,2]
            need=delta[i,j]+headroom-np.sqrt(x*x+y*y+z*z)
            if need>worst:worst=need;index=k
        if index>=0:
            x=X[i,index,0]-X[j,index,0];y=X[i,index,1]-X[j,index,1];z=X[i,index,2]-X[j,index,2]
            distance=np.sqrt(x*x+y*y+z*z)
            nx,ny,nz=(x/distance,y/distance,z/distance) if distance>0 else (1.,0.,0.)
            for k in range(X.shape[1]):
                scale=omega*worst*G[k,index]/G[index,index]
                px=scale*nx;py=scale*ny;pz=scale*nz
                X[i,k,0]+=wi*px;X[i,k,1]+=wi*py;X[i,k,2]+=wi*pz
                X[j,k,0]-=wj*px;X[j,k,1]-=wj*py;X[j,k,2]-=wj*pz
        if not segment_pushes:continue
        worst=0.;index=-1;best_alpha=0.
        for k in range(X.shape[1]-1):
            alpha,cx,cy,cz,ex,ey,ez,distance=refined_geometry(X,i,j,k)
            target=delta[i,j]+buffer
            for q in (k,k+1):
                if G[q,q]==0:
                    x=X[i,q,0]-X[j,q,0];y=X[i,q,1]-X[j,q,1];z=X[i,q,2]-X[j,q,2]
                    target=min(target,np.sqrt(x*x+y*y+z*z))
            response=(1-alpha)**2*G[k,k]+2*alpha*(1-alpha)*G[k,k+1]+alpha**2*G[k+1,k+1]
            need=target-distance
            if need>worst and response>0:worst=need;index=k;best_alpha=alpha
        if index>=0:
            k=index;alpha=best_alpha
            _,cx,cy,cz,ex,ey,ez,distance=refined_geometry(X,i,j,k)
            length=np.sqrt(ex*ex+ey*ey+ez*ez)
            if distance>32*np.finfo(np.float64).eps*max(1.,length):nx,ny,nz=cx/distance,cy/distance,cz/distance
            elif length>0:
                tx,ty,tz=ex/length,ey/length,ez/length
                axis=0;minimum=abs(tx)
                if abs(ty)<minimum:axis=1;minimum=abs(ty)
                if abs(tz)<minimum:axis=2
                if axis==0:nx,ny,nz=0.,tz,-ty
                elif axis==1:nx,ny,nz=-tz,0.,tx
                else:nx,ny,nz=ty,-tx,0.
                norm=np.sqrt(nx*nx+ny*ny+nz*nz);nx/=norm;ny/=norm;nz/=norm
            else:nx,ny,nz=1.,0.,0.
            response=(1-alpha)**2*G[k,k]+2*alpha*(1-alpha)*G[k,k+1]+alpha**2*G[k+1,k+1]
            for q in range(X.shape[1]):
                scale=omega*worst*((1-alpha)*G[q,k]+alpha*G[q,k+1])/response
                px=scale*nx;py=scale*ny;pz=scale*nz
                X[i,q,0]+=wi*px;X[i,q,1]+=wi*py;X[i,q,2]+=wi*pz
                X[j,q,0]-=wj*px;X[j,q,1]-=wj*py;X[j,q,2]-=wj*pz
