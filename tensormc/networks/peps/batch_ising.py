import jax
import jax.numpy as jnp
import jax.scipy as jsp
from functools import reduce, partial
import numpy as np
import time, copy
import tensormc.misc as misc
import tensormc.misc_jax as misc_j
import tensormc.networks.peps.tensor as tensor
import tensormc.networks.peps.cmps as cmps
from tensormc.networks.peps.compress import SL_compress
from tensormc.networks.peps.batch import get_x1, get_x2
from jax.numpy import einsum
#------------------------------------------------------------------------------
@jax.jit
def coupling_ZZ(ps):
    r'''
    Nearest-neighbor sum_<ij> Z_i Z_j with Z_i = 1 - 2 s_i (s = 0 -> Z = 1, s = 1 -> Z = -1).
    Input:
        ps      : (Lx, Ly, Nb) samples
    Return:
        H       : (Nb,) sum_<ij> Z_i Z_j
    '''
    ps_spin = jnp.transpose(1-2*jnp.array(ps), [2,0,1]) #[Nb, Lx, Ly]
    ZZ_ver  = ps_spin[:, :, :-1] * ps_spin[:, :, 1:] #(Nb,Lx,Ly-1)
    ZZ_hor  = ps_spin[:, :-1, :] * ps_spin[:, 1:, :] #(Nb,Lx-1,Ly)

    return jnp.sum(ZZ_ver, axis=(1, 2)) + jnp.sum(ZZ_hor, axis=(1, 2)) #(Nb,)
#------------------------------------------------------------------------------
@jax.jit
def coupling_onesite(peps, ps, env, O=None):
    r'''
    One-site local estimators <s|O_i|Psi>/<s|Psi> for every site i. Front/end columns are
    unrolled and the bulk between get_x1(Ls) and get_x2(Rs) uses jax.lax.scan.
    Input:
        peps    : columns of PEPS tensors (p, l, r, d, u)
        ps      : samples by column and row
        env     : {'LE', 'RE'} column environments
        O       : (nd, nd) one-site operator; None for sigma^x
    Return:
        Hs      : (Lx, Ly) nested list of (Nb,) estimators
    '''
    print('Compile coupling_onesite()')
    Nb  = len(ps[0][0])
    Lx  = len(peps)
    Ly  = len(peps[0])
    LE  = env.get('LE')
    RE  = env.get('RE')
    ps  = jnp.array(ps)
    dtype   = peps[0][0].dtype

    def step(x, mps, L, R):
        r'''
        One-site estimators for one column.
        Input:
            x       : column index
            mps     : PEPS tensors in column x
            L, R    : surrounding column environments
        Return:
            H_col   : (Ly,) nested list of (Nb,) one-site estimators
        '''
        ps_col  = ps[x]
        W       = cmps.slice_p_col(mps, ps_col)
        BE, nrm_Bs  = tensor.SM_env(L, W, R, side='B')
        TE, nrm_Ts  = tensor.SM_env(L, W, R, side='T')
        assert BE[-1].shape == (Nb, 1, 1, 1)
        N_loc       = BE[-1][:, 0, 0, 0]
        nrm_full    = nrm_Bs[-1]
        triv    = tensor.trivial_E(Nb, 3, dtype)
        ones    = jnp.ones([Nb], tensor._hi_real(dtype))
        H_col   = []
        for y in range(Ly):
            B       = BE[y-1] if y-1 >= 0 else triv
            nrm_B   = nrm_Bs[y-1] if y-1 >= 0 else ones
            T       = TE[y+1] if y+1 <= Ly-1 else triv
            nrm_T   = nrm_Ts[y+1] if y+1 <= Ly-1 else ones
            if O is None:
                Wy  = tensor.slice_p(mps[y], (ps_col[y] + 1) % 2)
            else:
                sO  = jnp.take(O, ps_col[y], axis=0)
                Wy  = jnp.tensordot(sO, mps[y], [[1], [0]])
            B       = tensor.BT3(B, L[y], Wy, R[y])
            H_loc   = einsum('iabc,iabc->i', B, T)
            H_col.append(H_loc / N_loc * (nrm_B * nrm_T / nrm_full))
        return H_col

    def step_py(x):
        r'''
        Unrolled column x.
        Input:
            x       : column index
        Return:
            result  : result of step for column x
        '''
        print('-'*20, f'x: {x} (coupling_onesite)', '-'*20)
        return step(x, peps[x], Ls[x], Rs[x])
    def step_scan(_, x_):
        r'''
        Scanned bulk column x_ + x1.
        Input:
            _       : unused carry
            x_      : index into the stacked bulk
        Return:
            None, result : unchanged carry and result of step
        '''
        print('-'*20, f'x: {x_ + x1} (coupling_onesite)', '-'*20)
        L       = misc_j.take_x(LE_bulk, x_)
        R       = misc_j.take_x(RE_bulk, x_)
        mps     = misc_j.take_x(peps_bulk, x_)
        H_col   = step(x_ + x1, mps, L, R)
        return None, H_col

    xs  = list(range(Lx))
    Ls  = [cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1] for x in xs]
    Rs  = [cmps.trivial_E(Ly, Nb, dtype) if x == Lx-1 else RE[x+1] for x in xs]
    x1  = get_x1(Ls)
    x2  = max(get_x2(Rs), x1)
    Hs  = []
    #----- front -----
    for x in xs[:x1]:
        Hs.append(step_py(x))
    #----- middle -----
    if x2 > x1:
        xs_bulk     = jnp.arange(x2-x1)
        peps_bulk   = misc_j.stack_x(peps[x1:x2])
        LE_bulk     = misc_j.stack_x(Ls[x1:x2])
        RE_bulk     = misc_j.stack_x(Rs[x1:x2])
        _, H_col    = jax.lax.scan(step_scan, None, xs_bulk)
        Hs += [misc_j.take_x(H_col, x) for x in range(x2-x1)]
    #----- end -----
    for x in xs[x2:Lx]:
        Hs.append(step_py(x))
    return Hs
#------------------------------------------------------------------------------
def attempt_flip(keys, y, mps, ps, data, P_old, nrm_old, stats):
    r'''
    Metropolis single-spin-flip proposal at row y of one column. The acceptance ratio is
    (P_new / P_old) * (nrm_new / nrm_old)**2 with nrm_new = nrm_B * nrm_T.
    Input:
        keys    : (Nb,) PRNG keys
        y       : row index
        mps     : one column of PEPS tensors
        ps      : one column of samples, updated in place
        data    : {'L', 'R', 'B', 'T', 'nrm_B', 'nrm_T'}: column environments, unit bottom env
                  below row y, unit top env above row y, and their scales
        P_old   : (Nb,) |unit amplitude|^2 of the current samples
        nrm_old : (Nb,) scale of the current amplitude
        stats   : (2,) [N_attempt, N_accpt]
    Return:
        keys, P_old, nrm_old, ps, stats : updated after the accept/reject step
    '''
    print('Compile attempt_flip()')
    L   = data['L']
    R   = data['R']
    B   = data['B']
    T   = data['T']
    s0  = (ps[y] + 1) % 2
    W   = tensor.slice_p(mps[y], s0)
    B   = tensor.BT3(B, L[y], W, R[y])
    N_loc   = einsum('iabc,iabc->i', B, T)
    P_new   = jnp.abs(N_loc)**2
    nrm_new = data['nrm_B'] * data['nrm_T']
    ratio   = (P_new / P_old) * (nrm_new / nrm_old)**2
    def random_func(key_):
        r'''
        Uniform acceptance draw for one sample.
        Input:
            key_    : PRNG key
        Return:
            draw, key : uniform draw in [0, 1) and next PRNG key
        '''
        new_key, subkey = jax.random.split(key_)
        T_ = jax.random.uniform(subkey, minval=0, maxval=1, dtype=jnp.float64)
        return T_, new_key
    random_vec, keys = jax.vmap(random_func)(keys)
    accpt   = random_vec < ratio
    #----------------Update new ps-------------------
    ps[y]   = jnp.where(accpt, s0, ps[y])
    N_acpt  = jnp.sum(accpt.astype(jnp.int32))
    stats   = stats + jnp.array([accpt.shape[0], N_acpt])
    P_old   = jnp.where(accpt, P_new, P_old)
    nrm_old = jnp.where(accpt, nrm_new, nrm_old)
    return keys, P_old, nrm_old, ps, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter'])
def attempt_onecol(keys, mps, ps, L, R, Dl, biter):
    r'''
    Single-column Metropolis update: single-spin-flip proposals bottom to top (attempt_flip),
    then compression of the updated column into the next left environment.
    Input:
        keys    : (Nb,) PRNG keys
        mps     : one column of PEPS tensors
        ps      : one column of samples
        L, R    : left and right column environments
        Dl      : bond dimension of the compressed left environment
        biter   : SL_compress iterations (even)
    Return:
        keys    : (Nb,) PRNG keys
        ps      : updated column of samples
        L       : new left environment
        L_nrm   : (Nb,) norm of the new left environment
        eps     : SL_compress convergence error
        stats   : (2,) [N_attempt, N_accpt]
    '''
    print('Compile attempt_onecol()')
    t0  = time.time()
    Ly  = len(ps)
    Nb  = len(ps[0])
    dtype   = mps[0].dtype
    stats   = jnp.array([0, 0], dtype=jnp.int32) #[N_attempt, N_accpt]

    W   = cmps.slice_p_col(mps, ps)
    TE, nrm_Ts = tensor.SM_env(L, W, R, side='T')

    assert TE[0].shape == (Nb,1,1,1), TE[0].shape
    N_loc   = TE[0][:,0,0,0]
    P_old   = jnp.abs(N_loc)**2
    nrm_old = nrm_Ts[0]
    triv    = tensor.trivial_E(Nb, 3, dtype)
    ones    = jnp.ones([Nb], tensor._hi_real(dtype))
    B       = triv
    nrm_B   = ones
    for y in range(Ly):
        T       = TE[y+1] if y+1 <= Ly-1 else triv
        nrm_T   = nrm_Ts[y+1] if y+1 <= Ly-1 else ones
        data    = {'L': L, 'R': R, 'B': B, 'T': T, 'nrm_B': nrm_B, 'nrm_T': nrm_T}
        # -----------MC attempts--------------
        keys, P_old, nrm_old, ps, stats = attempt_flip(keys, y, mps, ps, data, P_old, nrm_old, stats)
        # -----------------------------------
        s0  = ps[y]
        LL  = tensor.slice_p(mps[y], s0)
        B   = tensor.BT3(B, L[y], LL, R[y])
        B, s = tensor._renorm_E(B)
        nrm_B = nrm_B * s
    W   = cmps.slice_p_col(mps, ps)
    keys, L, L_nrm, eps, _ = SL_compress(keys, W, L, Dl, 'L', biter)
    return  keys, ps, L, L_nrm, eps, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter'])
def MC_sweep_onecol(keys, peps, ps, Dl, RE, biter):
    r'''
    Left-to-right Metropolis sweep with single-column updates (attempt_onecol). Front/end columns
    are unrolled; the bulk from misc.get_x1(D, Dl) to get_x2(Rs) uses jax.lax.scan.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : columns of PEPS tensors (p, l, r, d, u)
        ps      : samples by column and row
        Dl      : bond dimension of the compressed left environments
        RE      : right environments
        biter   : SL_compress iterations (even)
    Return:
        keys    : (Nb,) PRNG keys
        env     : {'LE', 'epsL_MC', 'p_accpt'}
        ps      : new samples by column
    '''
    print('Compile MC_sweep_onecol()')
    dtype   = peps[0][0].dtype
    def step_py(carry, x):
        r'''
        Unrolled sweep step at column x.
        Input:
            carry   : sweep state
            x       : column index
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x} (MC step_py)', '-'*20)
        keys, L, stats = carry
        keys, ps_col, L, nrm, eps, stats_ = \
                attempt_onecol(keys, peps[x], ps[x], L, Rs[x], Dl, biter)
        stats   += stats_
        return (keys, L, stats), (ps_col, L, nrm, eps)
    def step_scan(carry, x):
        r'''
        Scanned sweep step at bulk index x.
        Input:
            carry   : sweep state
            x       : index into the stacked bulk
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x} (MC step_scan)', '-'*20)
        keys, L, stats = carry
        R       = misc_j.take_x(RE_bulk, x)
        mps     = misc_j.take_x(peps_bulk, x)
        ps_col  = misc_j.take_x(ps_bulk, x)
        keys, ps_col, L, nrm, eps, stats_ = \
                attempt_onecol(keys, mps, ps_col, L, R, Dl, biter)
        stats   += stats_
        return (keys, L, stats), (ps_col, L, nrm, eps)

    ps_new, LE, LE_nrm, epsL = [], [], [], []
    stats   = jnp.array([0, 0], dtype=jnp.int32) #[N_attempt, N_accpt]
    Lx      = len(ps)
    Ly      = len(ps[0])
    Nb      = len(ps[0][0])
    xs      = list(range(Lx))
    Rs      = [cmps.trivial_E(Ly, Nb, dtype) if x == Lx-1 else RE[x+1] for x in xs]
    D       = peps[0][0].shape[2]
    x1      = min(misc.get_x1(D, Dl) if D > 1 else 0, Lx)
    x2      = max(get_x2(Rs), x1)
    carry   = keys, cmps.trivial_E(Ly, Nb, dtype), stats
    #----- front -----
    for x in xs[:x1]:
        carry, (ps_col, L, nrm, eps) = step_py(carry, x)
        ps_new.append(ps_col)
        LE.append(L)
        LE_nrm.append(nrm)
        epsL.append(eps)
    #----- middle -----
    if x2 > x1:
        peps_bulk   = misc_j.stack_x(peps[x1:x2])
        ps_bulk     = misc_j.stack_x(ps[x1:x2])
        RE_bulk     = misc_j.stack_x(Rs[x1:x2])
        xs_bulk     = jnp.arange(x2-x1)
        carry, Y    = jax.lax.scan(step_scan, carry, xs_bulk)
        ps_new      += [misc_j.take_x(Y[0], i) for i in range(x2-x1)]
        LE          += [misc_j.take_x(Y[1], i) for i in range(x2-x1)]
        LE_nrm      += list(Y[2])
        epsL        += list(Y[3])
    #----- end -----
    for x in xs[x2:Lx]:
        carry, (ps_col, L, nrm, eps) = step_py(carry, x)
        ps_new.append(ps_col)
        LE.append(L)
        LE_nrm.append(nrm)
        epsL.append(eps)

    keys, _, stats = carry
    env = {'LE': LE, 'epsL_MC': epsL, 'p_accpt': stats[1]/stats[0]}
    return  keys, env, ps_new
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter'])
def MC_sweep_col_ds(keys, peps, ps, Dl, RE, biter):
    r'''
    Direct-sampling sweep. For each column x, compress the unsliced column against R and then L
    into a boundary MPS, sample the column exactly from |<s|Psi>|^2 (cmps.direct_sample), and
    compress the sampled column against L into the next left environment.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : columns of PEPS tensors (p, l, r, d, u)
        ps      : samples by column and row, overwritten
        Dl      : bond dimension of the compressed environments
        RE      : right environments
        biter   : SL_compress iterations (even)
    Return:
        keys    : (Nb,) PRNG keys
        env     : {'LE', 'epsL_MC', 'p_accpt'}; p_accpt is 1
        ps      : direct samples by column
    '''
    print('Compile MC_sweep_col_ds()')
    t0  = time.time()
    Nb  = len(ps[0][0])
    Lx  = len(ps)
    Ly  = len(ps[0])
    nd      = peps[0][0].shape[0]
    dtype   = peps[0][0].dtype
    LE, LE_nrm, epsL    = [], [], []
    for x in range(Lx):
        r'''
        P_ratio = |<L|peps_new[x]|R>|^2/|<L|peps[x]|R>|^2
        same <L| and |R> for P_old and P_new
        col_0 = peps_proj[x]
        '''
        print('-'*20, 'x:', x, '(MC)', '-'*20)
        L   = cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1]
        R   = cmps.trivial_E(Ly, Nb, dtype) if x == Lx - 1 else RE[x+1]
        W   = [w.reshape((w.shape[0]*w.shape[1],) + w.shape[2:]) for w in peps[x]]
        W   = [jnp.broadcast_to(w, (Nb,) + w.shape) for w in W] #copy Nb times
        keys, W, _, eps, _ = SL_compress(keys, W, R, Dl, 'R', biter)
        W           = [w.reshape((Nb, nd, w.shape[1]//nd) + w.shape[2:]) for w in W] #(p,
        W           = [w.transpose([0,2,1,3,4]) for w in W]
        keys, W, *_ = SL_compress(keys, W, L, Dl, 'L', biter)
        keys, ps[x] = cmps.direct_sample(keys, W)  #W in 'B' form (Nb,p,d,u)
        keys, L, L_nrm, *_ = SL_compress(keys, \
                cmps.slice_p_col(peps[x], ps[x]), L, Dl, 'L', biter)
        LE.append(L)
        LE_nrm.append(L_nrm)
        epsL.append(eps)
    env = {'LE': LE, 'epsL_MC': epsL, 'p_accpt': 1}
    return  keys, env, ps
