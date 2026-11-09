"""Serial Gaussian pair projections: physical masses, no fastmath/reordering."""
import math
from numba import njit


@njit(cache=True)
def project_block(x, pairs, targets, masses, begin, end):
    worst = 0.
    N = x.shape[1]-1
    for index in range(begin, end):
        j, l = pairs[index, 0], pairs[index, 1]
        total = masses[j]+masses[l]
        wj, wl = masses[l]/total, masses[j]/total
        for k in range(2, N):
            dx = x[j,k,0]-x[l,k,0]
            dy = x[j,k,1]-x[l,k,1]
            dz = x[j,k,2]-x[l,k,2]
            distance = max(math.sqrt(dx*dx+dy*dy+dz*dz), 1e-9)
            need = targets[index]-distance
            if need > 0.:
                worst = max(worst, need)
                for c, d in enumerate((dx,dy,dz)):
                    direction = d/distance
                    x[j,k,c] += wj*need*direction
                    x[l,k,c] -= wl*need*direction
    return worst


def warmup():
    """Compile the actual array signature without consuming a timed trial."""
    import numpy as np
    project_block(np.zeros((2,5,3)),np.array([[0,1]],dtype=np.int64),
                  np.ones(1),np.ones(2),0,1)
