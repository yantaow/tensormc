import jax
import jax.numpy as jnp
import numpy as np
import tensormc.networks.fpeps.sparse as sparse

from functools import partial

#------------------------------------------------------------------------------
def clean_OD(peps, st='', verbose=True):
    r'''
    Zero out the (should-be-zero) off-diagonal charge-violating elements of each site tensor,
    in place, and report their norm.

    Input:
        peps    : Lx x Ly list of (q, T) fPEPS tensors (modified in place)
        st      : label string printed in front of the reported norm
        verbose : whether to print the off-diagonal norm
    Return:
        None    : tensors in peps are cleaned in place
    '''
    OD  = []
    Lx  = len(peps)
    Ly  = len(peps[0])

    for x in range(Lx):
        col = []
        for y in range(Ly):
            q, T    = peps[x][y]
            mask    = get_mask(T, q=q, N=2)
            col.append(np.linalg.norm(T * (1-mask)))
            peps[x][y] = q, T * mask
        OD.append(col)
    if verbose:
        print(st, 'OD  :', np.linalg.norm(OD))
#------------------------------------------------------------------------------
def measure_OD(peps, st=''):
    r'''
    Measure (without modifying) the norm of the (should-be-zero) off-diagonal charge-violating
    elements of each site tensor.

    Input:
        peps    : Lx x Ly list of (q, T) fPEPS tensors
        st      : label string printed in front of the reported norm
    Return:
        None    : prints the off-diagonal norm
    '''
    OD  = []
    Lx  = len(peps)
    Ly  = len(peps[0])

    for x in range(Lx):
        col = []
        for y in range(Ly):
            T   = peps[x][y]
            assert isinstance(peps[x][y], tuple)
            q, T = T
            mask = get_mask(T, q, N=2)
            col.append(np.linalg.norm(T * (1-mask)))
        OD.append(col)
    np.printoptions(precision=15, linewidth=1000) #override the global np printoptions
    print(st, 'OD  :', np.linalg.norm(OD))
#------------------------------------------------------------------------------
def get_mask(T, q=0, N=2):
    r'''
    UNBATCHED. Charge-conservation mask for a single site tensor.
        mask[idx] = 1 where T[idx] is charge-allowed, 0 where it should be zero.

    Input:
        T   : site tensor (p,l,r,d,u); p=2 spinless, p=4 spinful
        q   : gauge charge of the site
        N   : ZN modulus (2 for Z2)
    Return:
        mask : int32 array of T.shape, 1 on charge-allowed entries
    '''
    shape = T.shape
    chunk = [(1 if d == 1 else d // 2) for d in shape]
    def mask(q):
        r'''
        Input:
            q : site charge
        Return:
            mask : charge-conserving indicator with the tensor shape
        '''
        def f(*args):
            r'''
            Input:
                args : physical and virtual tensor indices
            Return:
                allowed : indicator that the indices sum to the site charge
            '''
            return jnp.asarray(sum([i//c for i, c in zip(args, chunk)]) % N == q % N, dtype=jnp.int32)
        return jnp.fromfunction(f, shape, dtype=jnp.int32)

    if shape[0] == 2: #spinless
        return mask(q)
    elif shape[0] == 4: #spinful
        return mask(q)[[0,2,1,3],:,:,:,:]
    else:
        raise ValueError
#------------------------------------------------------------------------------
@jax.jit
def to_array(V, ref):
    r'''
    Inverse of to_vec(): scatter a flat parameter vector back into the (q, T) fPEPS layout.

    Input:
        V   : (Np,) flat parameter vector (the thin, per-site per-k layout)
        ref : a reference (q, T) fPEPS providing shapes/charges (UNCHANGED)
    Return:
        V_array : Lx x Ly list of site tensors reconstructed from V
    '''
    Lx      = len(ref)
    Ly      = len(ref[0])
    i       = 0
    V_array = []
    for x in range(Lx):
        col = []
        for y in range(Ly):
            assert isinstance(ref[x][y], tuple)
            Q, A = ref[x][y]  #q: gauge charge of T
            shp0 = A.shape
            shp = [i for i in shp0[1:] if i != 1]  #squeeze
            shp = [shp[0]//2] + shp[1:]
            T   = []
            for k in range(shp0[0]): #also works for spinful without perm
                dim = np.prod(shp)
                t   = jnp.reshape(V[i:i+dim], shp)
                q   = (Q+k)%2
                _,t = sparse.fill_thin((q,t), 0, in_='bunch')
                i   += dim
                T.append(t)
            T   = jnp.stack(T, axis=0)
            T   = T.reshape(shp0)  #put back trivial axis
            col.append(T)
        V_array.append(col)
    return V_array
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['batched'])
def to_vec(peps, batched=False):
    r'''
    Exact inverse of to_array().

    Input:
        peps    : 2D list of (q, T) tuples.
                  T shape: (p,l,r,d,u)               if batched=False
                           (Nb,p,l,r,d,u)            if batched=True
                  When batched, the leading Nb axis is a *batch* of tangent
                  tensors (used to vectorize a whole basis of gauge vectors at
                  once); q is a single scalar charge shared by the batch.
    Return:
        V       : (Np,)      if batched=False
                  (Nb, Np)   if batched=True
        The per-site, per-physical-k, thin (charge (q+k)%2, silenced z=0)
        layout matches to_array()/hit_p() exactly.
    '''
    print('Compile Z2.to_vec()')
    Lx  = len(peps)
    Ly  = len(peps[0])
    z   = 0
    Os  = []
    for x in range(Lx):
        for y in range(Ly):
            Q, A    = peps[x][y]
            shp0    = A.shape                       #(p,l,r,d,u) [+Nb in front]
            p       = shp0[1] if batched else shp0[0]
            vshp    = shp0[2:] if batched else shp0[1:]  #virtual legs (l,r,d,u)
            vsq     = [d for d in vshp if d != 1]        #squeeze trivial legs
            vsq     = [vsq[0] // 2] + vsq[1:]            #thin: halve silenced z=0
            for k in range(p):
                q   = (Q + k) % 2
                t   = A[:, k, ...] if batched else A[k, ...]
                if batched:
                    Nb  = shp0[0]
                    t   = t.reshape([Nb] + [d for d in vshp if d != 1])
                    q_a = jnp.full((Nb,), q, dtype=jnp.int32)  #per-batch charge
                    _,t = sparse.slice_fat_batch((q_a, t), z)  #fat -> thin
                    Os.append(t.reshape([Nb, -1]))
                else:
                    t   = t.reshape([d for d in vshp if d != 1])
                    _,t = sparse.slice_fat((q, t), z)         #fat -> thin
                    Os.append(t.reshape([-1]))
    axis    = 1 if batched else 0
    return jnp.concatenate(Os, axis=axis)

