"""Same clash criteria and lexicographic output; constant-time exclusion lookup."""
import numpy as np
from scipy.spatial import cKDTree

def install_clash_lookup(geometry):
    n=len(geometry.heavy)
    excluded=np.zeros((n,n),dtype=bool);zero=np.zeros((n,n),dtype=bool)
    for i,j in geometry.excluded:excluded[i,j]=True
    for i,j in geometry.zero_excluded:zero[i,j]=True
    def bad_clashes(x):
        pairs=cKDTree(x).query_pairs(geometry.cd,output_type='ndarray')
        if not len(pairs):return np.empty((0,2),dtype=int)
        a,b=pairs.T;bad=~excluded[a,b]
        candidates=np.flatnonzero(~bad & ~zero[a,b])
        # Keep the original one-vector norm operation and strict threshold.
        for k in candidates:
            if np.linalg.norm(x[a[k]]-x[b[k]])<.65:bad[k]=True
        pairs=pairs[bad]
        return pairs[np.lexsort((pairs[:,1],pairs[:,0]))] if len(pairs) else np.empty((0,2),dtype=int)
    geometry.bad_clashes=bad_clashes
