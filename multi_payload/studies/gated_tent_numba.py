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
