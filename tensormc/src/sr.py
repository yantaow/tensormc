import os
import sys
import random
from functools import partial
import numpy as np
import scipy as sp
import time
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import tensormc.misc_jax as misc_j
import tensormc.src.jax_custom as jax_custom
from jax.sharding import Mesh, NamedSharding, PartitionSpec as PS, AxisType

if getattr(sys, 'use_jaxmg', False):
    import jaxmg
    print('Use jaxmg cholesky in sr.py') #multi-card
else:
    sys.use_jaxmg = False
    print('Use jsp cholesky in sr.py')

# Auto, not the jax>=0.10 Explicit default: must match the ps/keys mesh (run files) and
# src/vmc.py:_mesh, else compute_local mixes Auto/Explicit inputs. See peps/tensor.py:slice_p.
mesh    = jax.make_mesh((jax.local_device_count(),), ('batch',), axis_types=(AxisType.Auto,))
pbatch  = PS('batch')
shard   = NamedSharding(mesh, pbatch)

if sys.use_jaxmg:
    # jaxmg 1.0 (cuSOLVERMp) is SPMD: one Python process per GPU. The matrix is
    # sharded over a 2D process grid (pr, pc); build a balanced grid from the
    # global device count so this works both one-process-per-GPU (the supported
    # launch) and single-process-multi-device (mesh builds, but potrs will reject).
    _mg_nd    = len(jax.devices())
    _mg_pc    = max(d for d in range(1, int(_mg_nd**0.5) + 1) if _mg_nd % d == 0)
    _mg_pr    = _mg_nd // _mg_pc
    mg_mesh   = jax.make_mesh((_mg_pr, _mg_pc), ('pr', 'pc'))
    mg_Aspec  = PS('pr', 'pc')
    mg_bspec  = PS('pr', None)
    mg_T_A    = int(getattr(sys, 'jaxmg_T_A', 256))
    print(f'jaxmg 1.0 grid: {_mg_pr}x{_mg_pc}, T_A={mg_T_A}')

#------------------------------------------------------------------------------
def simple_SR(O, H):
    r'''
    solve O^dagO X = O^dagH
    O and H do NOT need centering.

    Input:
        O       : (Nb, Np) logarithmic derivatives
        H       : (Nb,) local energies
    Return:
        X       : solution to the uncentered SR equation
        info_sr : residual and gradient diagnostics
    '''
    shp = O.shape
    gd  = O.T.conj() @ H
    S   = O.T.conj() @ O
    X   = jsp.linalg.solve(S, gd, assume_a='pos')
    err = jnp.linalg.norm(S @ X - gd)**2
    info_sr = {'NbxNp': shp, 'error_0': err, 'error': err, '|gd|': jnp.linalg.norm(gd), '|X|': jnp.linalg.norm(X)}
    print('info_sr:', info_sr)
    return X, info_sr
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['SR'])
def sr_Sg(S, gd, reg, SR=3, Q=None, tol=1e-5):
    r'''
    solve O^dagO X = O^dagH
    O and H do NOT need centering.

    Input:
        S       : (Np, Np) SR matrix
        gd      : (Np,) gradient vector
        reg     : diagonal regularization
        SR      : full-SR solver choice (1, 2, or 3)
        Q       : optional gauge-free basis
        tol     : iterative-solver tolerance
    Return:
        X       : regularized SR update
        info    : residual and gradient diagnostics
    '''
    S_  = S  #make a copy
    gd_ = gd

    if Q is not None:
        S   = S @ Q
        S   = Q.T.conj() @ S
        gd  = Q.T.conj() @ gd
    Np  = S.shape[0]
    S   += reg * jnp.eye(Np, dtype=S.dtype)

    if SR == 1:
        X, info = jax_custom.cg(S, gd, tol=tol)
    elif SR == 2:
        X, info = solve_svd(S, gd)
    elif SR == 3:
        X, info = solve_chol(S, gd)
    err     = jnp.linalg.norm(S @ X - gd)**2
    gd_nrm  = jnp.linalg.norm(gd)
    del S, gd

    if Q is not None:
        X   = Q @ X
    err_0   = jnp.linalg.norm(S_ @ X - gd_)**2

    info    |= {'Np_c': Np, 'error': err, 'error_0': err_0, '|gd|': gd_nrm, '|X|': jnp.linalg.norm(X)}
    print('info_sr  :', info)
    return X, info
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['SR', 'batch'])
def sr(O, H, reg, tol=1e-5, SR=1, Q=None, peps=None, batch=None, P=None):
    r'''
    Solve the SR equation with various methods

    NOTE: the `peps`/`batch` args are named for PEPS but are backend-agnostic.
    The minSR path (SR 7-9) treats `peps` and the sample/o pytrees generically
    (via jax.tree_util.tree_leaves), so it works for MPS too: pass the mps tensor
    list as `peps` and the mps batch module as `batch`.

    Input:
        O       : (Nb, Np) derivatives or (o, ps) for minSR
        H       : (Nb,) local energies
        reg     : diagonal regularization
        tol     : iterative-solver tolerance
        SR      : solver selection (1-3 full-SR, 7-8 minSR)
        Q       : optional gauge-free basis
        peps    : network tensors for minSR
        batch   : network batch module for minSR
        P       : optional sample weights
    Return:
        X       : SR update in parameter coordinates
        info    : residual and gradient diagnostics
    '''
    H   = H - jnp.average(H, weights=P) #NOTE: This seems important for convergence
    if SR == 1:
        X, info = solve_SR(O, H, reg, P=P, solve='cg', tol=tol, Q=Q)
    elif SR == 2:
        X, info = solve_SR(O, H, reg, P=P, solve='svd', Q=Q)
    elif SR == 3:
        X, info = solve_SR(O, H, reg, P=P, solve='chol', Q=Q)
    elif SR == 7:
        X, info = solve_minSR_o(O, H, reg, solve='svd', peps=peps, batch=batch)
    elif SR == 8:
        X, info = solve_minSR_o(O, H, reg, solve='chol', peps=peps, batch=batch)
    else:
        raise ValueError(f'unsupported SR={SR}')

    if SR < 7:
        O   = O - jnp.average(O, axis=0, weights=P)
        H   = H - jnp.average(H, weights=P)
        gd  = jnp.average(O.conj() * H[:, None], axis=0, weights=P)
        def A(X, reg_):
            r'''
            Input:
                X       : parameter-space vector
                reg_    : diagonal regularization
            Return:
                AX      : centered SR matrix-vector product
            '''
            OX      = O @ X #(Nb,)
            OcOX    = jnp.einsum('ij, i->ij', O.conj(), OX) #(Nb, Np)
            OcOX_avg = jnp.average(OcOX, axis=0, weights=P) #(Np,)
            return OcOX_avg + X * reg_
        SX              = A(X, 0)                       # S @ X (no reg), reused below
        info['error_0'] = jnp.linalg.norm(SX-gd)**2
        info['|gd|']    = jnp.linalg.norm(gd)
        info['|X|']     = jnp.linalg.norm(X)
        info['gdX']     = jnp.real(jnp.vdot(gd, X))     # Re<gd,X>  (LM linear/2)
        info['XSX']     = jnp.real(jnp.vdot(X, SX))     # Re<X,S X> (LM quad/2)
    elif SR >= 7:
        o, ps   = O
        if P is None:
            Nb  = jax.tree_util.tree_leaves(o)[0].shape[0]
            P   = jnp.ones([Nb])
        P   = P/jnp.sum(P)
        H   = H - jnp.average(H, weights=P)
        gd  = batch.apply_Od(o, ps, P*H, peps)
        OX  = batch.apply_O(o, ps, X, peps) #(Nb,)
        OX  = OX - jnp.average(OX, weights=P)  #(Nb,)
        AX  = batch.apply_Od(o, ps, P*OX, peps)
        info['error_0'] = jnp.linalg.norm(AX-gd)**2
        info['|gd|']    = jnp.linalg.norm(gd)
        info['|X|']     = jnp.linalg.norm(X)
        info['gdX']     = jnp.real(jnp.vdot(gd, X))     # Re<gd,X>  (LM linear/2)
        info['XSX']     = jnp.real(jnp.vdot(X, AX))     # Re<X,S X> (LM quad/2)
    print('info_sr  :', info)
    return X, info
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['solve'])
def solve_SR(O, H, reg, P=None, solve='cg', tol=1e-5, Q=None):
    r'''
    Solve for X such that S X  = gd
    Input:
        O       : (Nb, Np) logarithmic derivatives
        H       : (Nb,) local energies
        reg     : diagonal regularization
        P       : (Nb,) optional sample weights
        solve   : solver name ('cg', 'svd', or 'chol')
        tol     : iterative-solver tolerance
        Q       : (Np, Np-Ng) gauge-free basis
    Return:
        X       : (Np,) solution to Sx = gd
        info    : solver diagnostics
    Intermediate:
        S   : <O^dag @ O> - <O^dag> <O>
        gd  : (Np,)  = <(O - O_avg)^dag (H-H_avg)>
    '''
    H   = H - jnp.average(H, weights=P)
    O   = O - jnp.average(O, axis=0, weights=P)
    gd  = jnp.average(O.conj() * H[:, None], axis=0, weights=P)
    if Q is not None:
        O   = O @ Q
        gd  = Q.T.conj() @ gd
        print('Q.shape  :', Q.shape)
    print(f'Compile solve_SR(solve={solve}), NbxNp_c={O.shape}')
    if solve == 'cg':
        def A(X):
            r'''
            Input:
                X       : parameter-space vector
            Return:
                AX      : regularized SR matrix-vector product
            '''
            OX      = O @ X #(Nb,)
            OcOX    = jnp.einsum('ij, i->ij', O.conj(), OX) #(Nb, Np)
            OcOX_avg = jnp.average(OcOX, axis=0, weights=P) #(Np,)
            return OcOX_avg + X * reg
        X, info = jax_custom.cg(A, gd, tol=tol)
    elif solve in ['svd', 'chol']:
        Nb, Np  = O.shape
        if P is not None:
            S = jnp.einsum('s,si,sj->ij', P, O.conj(), O)/jnp.sum(P)
        else:
            S = O.T.conj() @ O/Nb
        S       = S.at[jnp.diag_indices(Np)].add(reg)
        _solve  = solve_svd if solve == 'svd' else solve_chol
        X, info = _solve(S, gd)
    else:
        raise ValueError(f'unsupported solve={solve}')

    if Q is not None:
        X   = Q @ X
    return X, info
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['K'])
def get_OOdag_loop(o, ps, K):
    r'''
    Structure-agnostic: o and ps share the same pytree structure
    (2D o[x][y]/ps[x][y] for peps, 1D o[x]/ps[x] for mps).

    Input:
        o   : nested list of (Nb, l*d*r*u)
        ps  : nested list of samples: (Nb,)
        K   : int
    Return:
        OOd : (Ns, Ns)
    '''
    print('Compile get_OOd_loop()')

    o_leaves    = jax.tree_util.tree_leaves(o)
    ps_leaves   = jax.tree_util.tree_leaves(ps)
    OOd = 0
    for o_, p_ in zip(o_leaves, ps_leaves):
        for k in range(K):
            o2  = jnp.where((p_ == k)[:,None], o_, 0)
            OOd += o2 @ o2.T.conj()
    return OOd
#------------------------------------------------------------------------------
@jax.jit
def get_OOdag_mask(o, ps):
    r'''
    Structure-agnostic: o and ps share the same pytree structure
    (2D o[x][y]/ps[x][y] for peps, 1D o[x]/ps[x] for mps).

    Input:
        o   : nested list of (Nb, l*d*r*u)
        ps  : nested list of samples: (Nb,)
    Return:
        OOd : (Ns, Ns)
    '''
    print('Compile get_OOd_mask()')

    o_leaves    = jax.tree_util.tree_leaves(o)
    ps_leaves   = jax.tree_util.tree_leaves(ps)
    OOd = 0
    for o_, p_ in zip(o_leaves, ps_leaves):
        ood     = o_ @ o_.T.conj() #sharding: (batch, None)
        mask    = p_[:,None] == p_[None,:] #shardiing: (batch, None)
        OOd     += ood * mask
    return OOd
#------------------------------------------------------------------------------
@jax.jit
def get_OOdag_lgt_loop(o, ps, peps):
    r'''
    Input:
        o    : 2D list. o[x][y]: (Nb, Dl*Dr*Dd*Du)
        ps   : matter samples and gauge fields
        peps : network tensors and charge-sector shapes
    Return:
        OOd  : (Ns, Ns)
    '''
    print('Compile get_OOd_lgt_mask()')
    import tensormc.networks.gpeps.tensor as tensor  # get_ic uses sys.N (Z_N general; == gpeps for N=2)

    ps, ns = ps
    Lx  = len(o)
    Ly  = len(o[0])
    OOd = 0
    for x in range(Lx):
        for y in range(Ly):
            shp_ch, A = peps[x][y]  #A.shape = (Nc,1,l,r,d,u)
            Nc  = A.shape[0]  #Nc == prod(shp_ch)//N
            ic  = tensor.get_ic(x, y, ps, ns, shp_ch)   #vectorized charge index, (Ns,)
            for k in range(Nc):
                o2  = jnp.where((ic == k)[:,None], o[x][y], 0)
                ood = o2 @ o2.T.conj()  #sharding: (batch, None)
                OOd += ood
    return OOd
#------------------------------------------------------------------------------
@jax.jit
def get_OOdag_lgt_mask(o, ps, peps):
    r'''
    Input:
        o    : 2D list. o[x][y]: (Nb, Dl*Dr*Dd*Du)
        ps   : matter samples and gauge fields
        peps : network tensors and charge-sector shapes
    Return:
        OOd  : (Ns, Ns)
    '''
    print('Compile get_OOd_lgt_mask()')
    import tensormc.networks.gpeps.tensor as tensor  # get_ic uses sys.N (Z_N general; == gpeps for N=2)

    ps, ns = ps
    Lx  = len(o)
    Ly  = len(o[0])
    OOd = 0
    for x in range(Lx):
        for y in range(Ly):
            shp_ch, _ = peps[x][y]
            ood     = o[x][y] @ o[x][y].T.conj()            #sharding: (batch, None)
            ic      = tensor.get_ic(x, y, ps, ns, shp_ch)   #vectorized charge index, (Ns,)
            mask    = ic[:,None] == ic[None,:]              #sharding: (batch, None)
            OOd     += ood * mask
    return OOd
#------------------------------------------------------------------------------
def solve_minSR_o(O, H, reg, solve='chol', peps=None, batch=None, verbose=False):
    r'''
    Input:
        O       : (o, ps) hole tensors and sampled occupations
        H       : (Nb,) centered local energies
        reg     : diagonal regularization
        solve   : solver name ('chol' or 'svd')
        peps    : network tensors used for parameter shapes
        batch   : batch module providing apply_Od
        verbose : whether to print solver timings
    Return:
        X       : solution to S x = g
        info    : solver diagnostics

    notation:
        SR    matrix is S = Odag @ O
        minSR matrix is T = O @ Odag
    '''
    # print('Compile solve_minSR_o(solve={})'.format(solve))

    o, ps   = O
    t0      = time.time()
    if solve in ['chol', 'svd']:
        if isinstance(ps, tuple) and len(ps) == 2:  #ps = (ps, ns) for lgt
            T   = get_OOdag_lgt_loop(o, ps, peps)  #(Nb, Nb) sharded along axis-0
            #T = get_OOdag_lgt_mask(o, ps, peps)  #(Nb, Nb) sharded along axis-0
        else:
            p0  = jax.tree_util.tree_leaves(peps, is_leaf=lambda z: isinstance(z, tuple))[0]
            K   = p0[1].shape[0] if isinstance(p0, tuple) else p0.shape[0]
            T   = get_OOdag_loop(o, ps, K)  #(Nb, Nb) sharded along axis-0
            #T = get_OOdag_mask(o, ps)    #(Nb, Nb) sharded along axis-0
        T   = T.at[jnp.diag_indices(T.shape[0])].add(reg)
    else:
        raise ValueError(f'unsupported solve={solve}')
    t1      = time.time()

    if solve == 'svd':
        y, info = solve_svd(T, H)
    elif solve == 'chol' and sys.use_jaxmg:
        # jaxmg 1.0 solve_potrs shards A over (pr,pc) and b over (pr,None) itself.
        y, info = solve_potrs(T, H[:, None])  #T,H are donated -> not reusable after
        y       = y[:, 0]
    elif solve == 'chol':
        y, info = solve_chol(T, H)

    if jax.local_device_count() > 1:
        y   = jax.device_put(y, shard)
    t2      = time.time()

    X       = batch.apply_Od(o, ps, y, peps)
    if verbose:
        print('T.shape  :', T.shape, 'mem:', T.nbytes/(1024**3), 'GB')
        print('T.shard  :', T.sharding)
        print('y.shard  :', y.sharding)
        print('get T    :', t1-t0)
        print('solve    :', t2-t1)
    print('minSR t  :', time.time()-t0)
    return X, info
#------------------------------------------------------------------------------
@jax.jit
def solve_svd(A, b, rcond=None):
    r'''
    Input:
        A       : coefficient matrix in Ax = b
        b       : right-hand side
        rcond   : singular-value cutoff for least squares
    Return:
        x       : least-squares solution
        info    : residuals, rank, and singular values
    '''
    x, residuals, rank, s = jnp.linalg.lstsq(A, b, rcond=rcond)
    return x, {'error': residuals, 'rank': rank, 's': s}
#------------------------------------------------------------------------------
@jax.jit
def solve_chol(A, b):
    r'''
    Input:
        A       : positive-definite coefficient matrix in Ax = b
        b       : right-hand side
    Return:
        x       : Cholesky solution
        info    : squared residual norm
    '''
    x   = jsp.linalg.solve(A, b, assume_a='pos')  #uses cholesky decomposition
    return x, {'error': jnp.linalg.norm(A @ x - b)**2}
#------------------------------------------------------------------------------
# jaxmg.potrs manages its own internal jit/donation; do NOT wrap it in jax.jit
# (use potrs_shardmap_ctx to embed inside a larger jitted computation instead).
def solve_potrs(A, b):
    r'''
    Multi-GPU Cholesky solve of A x = b via jaxmg 1.0 (NVIDIA cuSOLVERMp),
    for Hermitian positive-definite A.

    jaxmg 1.0 is SPMD: the program must be launched with one Python process per
    GPU and call jax.distributed.initialize() at startup. A is sharded over the
    2D process grid (pr, pc) and b over (pr, None); see the module-level mg_mesh.

    NOTE: jaxmg.potrs donates A and b to the compiled solve -- do not reuse them
    after this call. Returns (x, info); info is empty since forming the residual
    would require an extra copy of the donated A.

    Input:
        A       : positive-definite coefficient matrix (donated)
        b       : right-hand side (donated)
    Return:
        x       : distributed Cholesky solution
        info    : empty diagnostic dictionary
    '''
    A = jax.device_put(A, NamedSharding(mg_mesh, mg_Aspec))
    b = jax.device_put(b, NamedSharding(mg_mesh, mg_bspec))
    x = jaxmg.potrs(A, b, T_A=mg_T_A, mesh=mg_mesh, matrix_specs=mg_Aspec)
    return x, {}


