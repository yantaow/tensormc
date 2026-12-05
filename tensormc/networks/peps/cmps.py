import sys
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import time
import copy
import tensormc.networks.peps.tensor as tensor
#  from tensormc.src.func import einsum

#------------------------------------------------------------------------------
def slice_p_col(cmps, ss):
    r'''
    Slice the physical leg of every tensor in a column.
    Input:
        cmps    : Ly-list of unbatched PEPS tensors
        ss      : Ly-list of (Nb,) physical indices
    Return:
        col     : Ly-list of sliced batched tensors
    '''
    return [tensor.slice_p(T, s) for T, s in zip(cmps, ss)]
#------------------------------------------------------------------------------
def contract(cmps):
    r'''
    Contract a column MPS whose physical leg has dimension 1 into one number per sample.
    Input:
        cmps    : Ly-list of (Nb, 1, l, r) tensors
    Return:
        amp     : (Nb,) contracted amplitudes
    '''
    Ts  = [jnp.squeeze(T, axis=1) for T in cmps] #(Nb,p,l,r) -> (Nb,l,r)
    N   = Ts[0]
    for T in Ts[1:]:
        N = jnp.matmul(N, T) #batched mat mul
    return N[:,0,0]
#------------------------------------------------------------------------------
def invert_cmps(cmps):
    r'''
    Reflect a column MPS along its direction, new[n] = old[Ly-1-n], swapping the last two legs.
    An A-form column MPS becomes a B-form one.
    Input:
        cmps    : Ly-list of column-MPS tensors
    Return:
        inv     : reflected column MPS
    '''
    return [jnp.swapaxes(t, -1, -2) for t in cmps[::-1]]
#------------------------------------------------------------------------------
def trivial_E(Ly, Nb, dtype):
    r'''
    Trivial left or right column environment.
    Input:
        Ly      : column height
        Nb      : number of samples
        dtype   : environment dtype
    Return:
        E       : Ly-list of (Nb, 1, 1, 1) all-ones environments
    '''
    return [jnp.ones([Nb,1,1,1], dtype=dtype) for i in range(Ly)]
#------------------------------------------------------------------------------
def overlap(bra, ket):
    r'''
    Batched overlap of two column MPS.
    Input:
        bra     : Ly-list of (Nb, p, d, u)
        ket     : Ly-list of (Nb, p, d, u)
    Return:
        ov      : (Nb,) <bra|ket>
    '''
    def _bt(b, l, r):
        r'''
        Input:
            b   : (dl, dr)
            l   : (p, dl, ul)
            r   : (p, dr, ur)
        Return:
            blr : (ul, ur)
        '''
        bl  = jnp.tensordot(b, l, [[0], [1]])
        return jnp.tensordot(bl, r, [[0,1], [1,0]])

    Ly  = len(bra)
    Nb  = bra[0].shape[0]
    B   = jnp.ones([Nb, 1, 1])
    for y in range(Ly):
        B   = jax.vmap(_bt)(B, bra[y].conj(), ket[y])
    assert B.shape == (Nb, 1, 1)
    return B[:, 0, 0]
#------------------------------------------------------------------------------
def conj(cmps):
    r'''
    Complex-conjugate every tensor of a column MPS.
    Input:
        cmps    : Ly-list of tensors
    Return:
        conj    : Ly-list of conjugated tensors
    '''
    return [t.conj() for t in cmps]
#------------------------------------------------------------------------------
def diff(cmps_0, cmps_1):
    r'''
    Batched scale-invariant squared distance of two columns,
    |A - B|^2 / (|A|^2 |B|^2) with |A - B|^2 = |A|^2 + |B|^2 - 2 Re<A|B>.
    Input:
        cmps_0  : first column, or None
        cmps_1  : second column, or None
    Return:
        diff    : (Nb,) distance, or 0 if both are None
    '''
    if cmps_0 is None and cmps_1 is None:
        return 0
    else:
        ov_00   = tensor.ZM_amp(cmps_0, conj(cmps_0))
        ov_11   = tensor.ZM_amp(cmps_1, conj(cmps_1))
        ov_01   = tensor.ZM_amp(cmps_0, conj(cmps_1))
        diff    = (ov_00 + ov_11 - 2 * ov_01.real)
        return diff / (ov_00 * ov_11)
#------------------------------------------------------------------------------
def direct_sample(keys, Psi):
    r'''
    Sample one column exactly from |<s|Psi>|^2, bottom to top.
    Input:
        keys    : (Nb,) PRNG keys
        Psi     : Ly-list of (Nb, p, d, u) column MPS in B-form
    Return:
        keys    : (Nb,) PRNG keys
        ps      : Ly-list of (Nb,) samples
    '''
    print('Compile direct_sample()')
#      def _direct_sample(key, mps):
#          r'''
#          unbatched
#          '''
#          Ly  = len(mps)
#          B   = jnp.ones((1,), dtype=mps[0][0].dtype) #single-layer bottom env
#          ps  = []
#          for y in range(Ly):
#              t   = jnp.einsum('d, pdu -> pu', B, mps[y])
#              rho = t @ t.conj().T
#              p   = jnp.diagonal(rho)
#              p   = p/jnp.sum(p) #(nd,)
#              key, subkey = jax.random.split(key)
#              s   =  jax.random.choice(subkey, p.shape[0], p=p)
#              ps.append(s)
#              B   = t[s, :]
#          return key, ps
#      return jax.vmap(_direct_sample)(keys, Psi)

    Ly  = len(Psi)
    Nb  = Psi[0].shape[0]
    B   = jnp.ones((Nb,1), dtype=Psi[0][0].dtype) #single-layer bottom env
    ps  = []
    for y in range(Ly):
        t   = jnp.einsum('id, ipdu -> ipu', B, Psi[y])
        rho = jnp.einsum('ipu, iqu -> ipq', t, t.conj())
        Ps  = jnp.diagonal(rho, axis1=1, axis2=2).real
        Ps  = Ps/(jnp.sum(Ps, axis=1)[:,None]) #(Nb,nd)
        def _sample(key, p): #p: (nd,)
            r'''
            Input:
                key : PRNG key for a sample
                p : probabilities over physical states
            Return:
                state, key : sampled physical state and next PRNG key
            '''
            key, subkey = jax.random.split(key)
            nd = p.shape[0]
            return key, jax.random.choice(subkey, nd, p=p)
        keys, ss = jax.vmap(_sample)(keys, Ps)
        ps.append(ss)
        idx = jnp.arange(Nb)
        B   = t[idx, ss, :]
    return keys, ps

