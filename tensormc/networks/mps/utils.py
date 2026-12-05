import numpy as np
import jax.numpy as jnp
#------------------------------------------------------------------------------
def get_ps(Nb, L, M, exact=False, configs=None):
    r'''
    Initial Mz-sector samples for a 1D chain.
    Input:
        Nb      : number of samples
        L       : chain length
        M       : number of up-spins per sample
        exact   : enumerate all configurations instead of sampling
        configs : precomputed list of occupied-site configurations (exact)
    Return:
        ps      : 1D list of (Nb,) int arrays, one per site
    '''
    ps = np.zeros([L, Nb], dtype=int)
    for n in range(Nb):
        config = configs[n] if exact else np.random.choice(L, M, replace=False)
        ps[list(config), n] = 1
    return [jnp.array(ps[x]) for x in range(L)]
