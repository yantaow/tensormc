import sys
import jax
import jax.numpy as jnp
import numpy as np
import tensormc.misc as misc
import tensormc.misc_jax as misc_j

#SAMPLE INDEX IS THE FIRST INDEX!!!
#------------------------------------------------------------------------------
def get_ic(x, y, ps, ns, shp_ch):
    r'''
    Get the vectorized charge index.

    Input:
        x, y    : site coordinates
        ps      : sampled matter occupations
        ns      : sampled gauge fields
        shp_ch  : charge dimensions of the site tensor
    Return:
        ic      : (Nb,) vectorized charge indices
    '''
    ch  = get_ch(x, y, ps, ns) #len-5 vec
    ic  = ch_to_i(ch, shp_ch, N=sys.N)   #(Nb,)  N=sys.N: Z_N gauge modulus (was hardcoded 2)
    return ic
#------------------------------------------------------------------------------
def get_ch(x, y, ps, ns):
    r'''
    Input:
        x, y    : site coordinates
        ps      : sampled matter occupations
        ns      : sampled gauge fields
    Return:
        ch      : (Nb, 5) matter and adjacent link charges
    '''
    p   = ps[x][y]
    nL  = ns[x-1][y][0]  #when x = 0, ns[-1][y][0] = ns[Lx-1][y][0] = 0
    nD  = ns[x][y-1][1]  #when y = 0, ns[x][-1][0] = ns[x][Ly-1][0] = 0
    nR  = ns[x][y][0]
    nU  = ns[x][y][1]
    return jnp.vstack((p, nL, nR, nD, nU)).T
#------------------------------------------------------------------------------
def ch_to_i(ch, shp_ch, N=2):
    r'''
    Input:
        ch      : (Nb, 5) dtype=int, charge information
        shp_ch  : (5,)  charge shape of peps tensor
    Return:
        i       : the index of the data = vectorized ch. (Nb,)
    '''
    i   = jax.vmap(misc_j.to_i, (0,None))(ch, shp_ch) #(Nb, 5) -> (Nb,)
    i   = i // N
    return i
#------------------------------------------------------------------------------
def i_to_ch(i, shp_ch, N=2):
    r'''
    entirely unbatched

    Invert ch_i = to_i(ch, shp_ch) // N.
    Gauge condition:
        n0 + n1 + n2 + n3 + n4 == 0 mod N
    Input:
        i       : scalar ch_i
        shp_ch  : length-5 shape tuple/list
        N       : gauge modulus
    Return:
        ch      : (5,) charge vector
    '''
    ks      = jnp.arange(N)
    full_is = i * N + ks
    candidates = jnp.array(jnp.unravel_index(full_is, shp_ch)).T  #(N,5)
    good    = (jnp.sum(candidates, axis=1) % N) == 0
    return candidates[jnp.argmax(good)] #assumes exactly one valid candidate
#------------------------------------------------------------------------------
def slice_p(T, ic, p, N=2):
    r'''
    Input:
        T   : data tensor (Nc, Dm=1, Dl, Dr, Dd, Du) #Dm = 1 for flavorless mode
        ic  : vectorized charge index
        p   : matter leg index (Nb,)
        N   : ZN gauge field
    Return:
        T   : (Nb, Dl, Dr, Dd, Du)  #a batched single-layer 4-leg tensor

    unbatched T--> batched Ts
    '''
    assert T.shape[1] == 1# and p < N
    T   = T[:,0,...]  #(Nc,Dl,Dr,Dd,Du)
    return jnp.take(T, ic, axis=0)  #[Nb, Dm, Dl, Dr, Dd, Du]
#      if Dm > 1:
#          idx = jnp.arange(Nb)
#          return T[idx, ic, p]

