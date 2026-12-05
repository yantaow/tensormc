import sys
import numpy as np
import pickle
import jax
import jax.numpy as jnp
import scipy as sp
import scipy.linalg
import itertools, cmath, time, copy, itertools
from functools import partial
import jax.numpy as jnp

#-------------------------------------------
def to_DP(x):
    r'''
    Cast to double precision: float -> float64, complex -> complex128.
    Integers/bools are left unchanged. Array-level analog of to_DT (to_DT
    is the dtype->dtype version). Reads x.dtype without materializing, so it
    is safe on JAX tracers and can be jax.tree.map-ped over mixed pytrees.
    '''
    try:
        dtype = x.dtype
    except AttributeError:
        dtype = np.asarray(x).dtype
    if np.issubdtype(dtype, np.complexfloating):
        return jnp.asarray(x, dtype=jnp.complex128)
    if np.issubdtype(dtype, np.floating):
        return jnp.asarray(x, dtype=jnp.float64)
    return x
#-------------------------------------------
def to_DT(dtype):
    r'''
    To double type: map a float/complex dtype to its double-precision form
    (float* -> float64, complex* -> complex128). Non floating/complex dtypes
    are returned unchanged.
    '''
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return jnp.complex128
    elif jnp.issubdtype(dtype, jnp.floating):
        return jnp.float64
    else:
        return dtype
#-------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def LR_invert(peps, fermion=False):
    r'''
    Mirror a PEPS about its vertical center axis (x -> Lx-1-x): reverse the column
    order and swap each tensor's left/right legs. The pivot is the lattice center --
    for even Lx the link between columns Lx//2-1 and Lx//2, for odd Lx the column
    Lx//2 (which maps to itself). Both are handled by peps[::-1].

    fermion=False : bosonic; per-tensor leg-permute [0,2,1,3,4] only (T = array).
    fermion=True  : all-even-charge Z2 fermionic PEPS (T = (q, data)); additionally
                    applies the swap gate sgn2(0,3) (physical <-> down), spinful-
                    bracketed with [[0,2,1,3]] -- the same gate rotate_T uses for a
                    rotation. Verified boundary+bulk columns, spinless+spinful.
                    Details: note/fpeps/z2_peps.
    '''
    def _f_boson(T):
        return T.transpose([0,2,1,3,4])  #unbatched
    def _f_fermion(qT):
        q, T    = qT
        T       = T.transpose([0,2,1,3,4])
        spinful = T.shape[0] == 4
        if spinful: T = T[[0,2,1,3],:,:,:,:]  #group physical charges
        T       = sgn2(T, 0, 3)           #physical <-> down swap gate
        if spinful: T = T[[0,2,1,3],:,:,:,:]
        return q, T
    _f  = _f_fermion if fermion else _f_boson
    inv = []
    for col in peps[::-1]:
        inv.append([_f(t) for t in col])
    return inv
#-------------------------------------------
def scale(T, v, axis):
    r'''
    Input:
        T   : jnp array
        v   : jnp vector
        axis: axis along which T is scaled by v
    Return:
        T'  : T'[...,axis,...] = T[...,axis,...] * v
    '''
    assert T.shape[axis] == len(v)

    shape = [1] * T.ndim
    shape[axis] = T.shape[axis]
    return T * v.reshape(shape)
#-------------------------------------------
def stack_x(lst):
    r'''
    Input:
        lst     : ND-list of arrays
                    N=2: lst[x][y] = a_xy
                    N=3: lst[x][y][z] = a_xyz
    Return:
        res     : (N-1)D-list of arrays
                    N=2: res[y] = jnp.concatenate((a_0y, a_1y, ...), axis=0
                         res[y][x] = a_xy
                    N=3: res[y][z] = jnp.concatenate((a_0yz, a_1yz, ...), axis=0
                         res[y][z][x] = a_xyz
    '''
    if len(lst) == 0:
        return []
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *lst)
#-------------------------------------------
def take_x(stacked_tree, x):
    r'''
    Input:
        stacked_tree: return of _stack_x
    Return:
        res     : (N-1)D-list
                   N=2: res = [stacked_tree[y][x] for y in Ly]
                   N=3: res = [[stacked_tree[y][z][x] for z in Lz] for y in Ly]
    '''
    return jax.tree.map(lambda a: a[x], stacked_tree)
#------------------------------------------------------------------------------
def to_i(inds, shape):
    r'''
    Input:
        inds    : (i0, i1, ...)
        shape   : (N0, N1, ...)
                  where i0 is the most sig., i1 second sig., etc.
                  i0 in [0, N0), i1 in [0, N1), etc.
    Return:
        i       : the vectorized index assusming slow-fast indexing
    '''
    subdims = jnp.cumprod(jnp.array(shape[::-1]))[::-1][1:]
    return jnp.sum(inds[:-1] * subdims) + inds[-1]
#------------------------------------------------------------------------------
from jax.sharding import AxisType as _AxisType
# Auto, not the jax>=0.10 Explicit default: keep this reshard mesh consistent with the
# run/vmc/sr meshes so Auto and Explicit arrays never mix. See peps/tensor.py:slice_p.
MESH = jax.make_mesh((jax.local_device_count(),), ('batch',), axis_types=(_AxisType.Auto,))
def reshard(O, target_axis):
    r'''
    Reshard a 2D array O between the row-sharded ('batch', None) and col-sharded (None, 'batch')
    layouts. Always pads along the *output* sharded axis so it splits evenly across devices.
    Input:
        O           : (Nb, Np) array to reshard
        target_axis : 0 for row-sharded output, 1 for col-sharded output
    Return:
        O           : resharded (and possibly padded) array
    '''
    from jax.sharding import NamedSharding, PartitionSpec as PS
    from jax.experimental.pjit import pjit

    assert target_axis in (0, 1)
    assert O.ndim == 2
    #assert isinstance(O.sharding, NamedSharding)

    ndev = MESH.shape["batch"]
    # --- robust asserts without "cur" ---
    if target_axis == 1:
        in_sh, out_sh = PS("batch", None), PS(None, "batch")
        pad_axis = 1
    else:
        in_sh, out_sh = PS(None, "batch"), PS("batch", None)
        pad_axis = 0

    # --- pad along the OUTPUT sharded axis ---
    n = O.shape[pad_axis]
    pad = (-n) % ndev
    if pad:
        zero = jnp.zeros((), dtype=O.dtype)
        pads = [(0, 0), (0, 0)]
        pads[pad_axis] = (0, pad)
        O = jax.lax.pad(O, zero, pads)

    in_named  = NamedSharding(MESH, in_sh)
    out_named = NamedSharding(MESH, out_sh)

    f = pjit(
        lambda x: jax.lax.with_sharding_constraint(x, out_named),
        in_shardings=in_named,
        out_shardings=out_named,
    )

    with MESH:
        return f(O)
#------------------------------------------------------------------------------
def get_time_mem(X=None, dev=-1):
    r'''
    X is an jnp array.

    To properly measure time, one has to disable JAX's asynchronous execution.
    '''
#      if X is not None:
#          if hasattr(X, "block_until_ready"):
#              X.block_until_ready()
#          else:
#              jax.tree.map(lambda x: x.block_until_ready() \
#                      if hasattr(x, "block_until_ready") else x, X)
    t = time.time()
    return t, 0
#      if hasattr(sys, "dev"):
#          dev = sys.dev
#      if dev >= 0:
#          import pynvml as nvml
#          nvml.nvmlInit()
#          h = nvml.nvmlDeviceGetHandleByIndex(dev)
#          used = nvml.nvmlDeviceGetMemoryInfo(h).used
#          nvml.nvmlShutdown()
#          m = used/1024**3  #in Gb
#      else:
#          m = 0
#      return t, m
#------------------------------------------------------------------------------
def get_time(X=None):
    r'''
    X is an jnp array.

    To properly measure time, one has to disable JAX's asynchronous execution.
    Set ``sys.no_block = True`` to skip the block_until_ready() sync -- e.g. when
    get_time is reached from inside a jitted step (tracers can't be blocked on) or
    to keep dispatch fully asynchronous.
    '''
    if getattr(sys, 'no_block', False):
        return time.time()
    if X is not None:
        if hasattr(X, "block_until_ready"):
            X.block_until_ready()
        else:
            jax.tree.map(lambda x: x.block_until_ready() \
                    if hasattr(x, "block_until_ready") else x, X)
    return time.time()
#------------------------------------------------------------------------------
def mem(x):
    return x.nbytes/1024**3
#------------------------------------------------------------------------------
def bytes_of(x):
    try:
        item = np.dtype(x.dtype).itemsize
        return int(x.size) * item
    except Exception:
        return 0
#------------------------------------------------------------------------------
def show_mem(name, pytree, top=-1):
    leaves = []
    for leaf in jax.tree_util.tree_leaves(pytree):
        if isinstance(leaf, jax.Array):
            leaves.append((leaf.shape, leaf.dtype, bytes_of(leaf)))
    leaves.sort(key=lambda t: t[2], reverse=True)
    total = sum(b for *_ , b in leaves)
    print(f"{name}: {total/1024**3:.2f} GiB, leaves={len(leaves)}")
    if top > 0:
        for i,(sh, dt, b) in enumerate(leaves[:top]):
            print(f"{i:2d}  {str(sh):>20}  {str(dt):>12}  {b/1024**3:8.3f} GiB")
#------------------------------------------------------------
def random_like(A, seed=0, dist='normal'):
    return random_jnp(A.shape, dtype=A.dtype, seed=seed, dist=dist)
#------------------------------------------------------------
def random_jnp(shape, seed=0, dtype=jnp.float64, dist='normal'):
    key = jax.random.PRNGKey(seed)
    if dist == 'normal' or dist == 'gaussian':
        return jax.random.normal(key, shape, dtype=dtype)
    elif dist == 'uniformP':
        return jax.random.uniform(key, shape, dtype=dtype, minval=0, maxval=1)
    elif dist == 'uniformNP':
        return jax.random.uniform(key, shape, dtype=dtype, minval=-1, maxval=1)
    else:
        raise ValueError
#------------------------------------------------------------
def random_jnp_old(shape, seed=0, dtype=jnp.float64):
    Nb  = shape[0]
    shp = shape[1:]
    def random_func(key_):
        T_ = jax.random.normal(key_, shp, dtype=dtype)
        return T_
    key  = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, Nb) #make this an input and update constantly
    T = jax.vmap(random_func)(keys)
    return T
#-------------------------------------------
def batched_random(keys, shape, dtype=jnp.float32, dist='normal'):
    r"""
    Input:
        keys    : (Nb,)
        shape   :
    Return
        new_keys: (Nb,)
        T       : (Nb,) + shape drawn from dist
    """
    dtype = jnp.dtype(dtype)
    is_complex = jnp.issubdtype(dtype, jnp.complexfloating)
    real_dtype = jnp.float32 if dtype == jnp.complex64 else jnp.float64

    if dist in ['normal', 'gaussian']:
        dist_func = jax.random.normal
    elif dist in ['uniform', 'uniformP']:
        dist_func = partial(jax.random.uniform, minval=0, maxval=1)
    elif dist in ['uniformNP']:
        dist_func = partial(jax.random.uniform, minval=-1, maxval=1)
    elif dist in ['exp', 'exponential']:
        dist_func = jax.random.exponential
    else:
        raise ValueError(f"Unknown dist: {dist}")

    def random_func(key_):
        key1, key2 = jax.random.split(key_)
        new_key = key1
        subkey = key2

        if is_complex:
            subkey_r, subkey_i = jax.random.split(subkey)
            re = dist_func(subkey_r, shape, dtype=real_dtype)
            im = dist_func(subkey_i, shape, dtype=real_dtype)
            T_ = (re + 1j * im) / jnp.sqrt(2)  # important!
            T_ = T_.astype(dtype)
        else:
            T_ = dist_func(subkey, shape, dtype=dtype)
        return new_key, T_
    return jax.vmap(random_func)(keys) #keys, T #(Nb,) + shape
#------------------------------------------------------------------------------
def sgn1(T, i, s):
    r'''
    unbatched
    Input:
        T   : an array, whose leg parity is 0 for indices in the first half, and 1 in the second half
    Return:
        T'  : T'=T * (-1)^(I*s)
    '''
    if T.shape[i] == 1 or s % 2 == 0:
        return T
    else:
        D       = T.shape[i]
        M       = D//2      #block size for charge 0
        sgn     = [1] * M + [-1] * (D-M)
        sgn     = jnp.asarray(sgn, dtype=T.dtype)
        shp     = [1] * T.ndim
        shp[i]  = D
        sgn     = sgn.reshape(shp)
        return T * sgn      #broadcast: [:,:,:] * [1,:,1] e.g. i = 1
#------------------------------------------------------------------------------
def sgn2(T, i, j):
    r'''
    unbatched
    Input:
        T   : an array, whose leg parity is 0 for indices in the first half, and 1 in the second half
    Return:
        T s.t. T *= (-1)^(parity i * parity * j)
    '''
    if T.shape[i] == 1 or T.shape[j] == 1:
        return T
    else:
        def make_M(I, J):
            r'''
            M_{ij} = (-1)**(i%(I//2) * j%(J//2))
            '''
            assert I % 2 == 0 and J % 2 == 0
            a = jnp.arange(I) // (I // 2)   # shape (I,)
            b = jnp.arange(J) // (J // 2)   # shape (J,)
            parity = (a & 1)[:, None] * (b & 1)[None, :]   # 0 or 1, shape (I, J)
            M = 1 - 2 * parity                             # 0->+1, 1->-1
            return M
        M   = make_M(T.shape[i], T.shape[j])
        shp = [1] * T.ndim
        shp[i] = T.shape[i]
        shp[j] = T.shape[j]
        M   = M.reshape(shp)
        return T * M  # broadcast
#-------------------------------------------------------------------------------
def rotate_T(T, r=1, fermion=False):
    r'''
    '''
    if jnp.asarray(T).ndim in [0, 1]: #ndim = 0 or 1
        return T
    elif T.ndim == 5:
        if r == 1:
            T = T.transpose([0,4,3,1,2])
        elif r == -1:
            T = T.transpose([0,3,4,2,1])
        else:
            raise ValueError
        if fermion:
            spinful = T.shape[0] == 4
            if spinful:
                T   = T[[0,2,1,3],:,:,:,:]
            T = sgn2(T, 0, 3) if r == 1 else sgn2(T, 0, 1)
            if spinful:
                T   = T[[0,2,1,3],:,:,:,:]
        return T
    else:
        raise ValueError
#-------------------------------------------------------------------------------
def rotate_array(A, r=1, fermion=False, x_=None, y_=None):
    r'''
    Input:
        A     : 2D list of jnp arrays, unchanged
        r     :  1 -> counterclock-wise rotation, pivot at (0,0)
                -1 -> clock-wise rotation, pivot at (0,0)
    Return:
        A_rot : rotated 2D list
    r'''
    assert r == 1 or r == -1

    if isinstance(A, jnp.ndarray) or isinstance(A, np.ndarray):
        if A.ndim == 1:
            return A
        else:
            ax = 0 if r == 1 else 1
            return jnp.flip(jnp.swapaxes(A, 0, 1), axis=ax)
    elif isinstance(A, list):
        Lx, Ly  = len(A), len(A[0])
        A_rot   = [[None for _ in range(Lx)] for _ in range(Ly)]
        for x in range(Ly):
            for y in range(Lx):
                A_rot[x][y] = A[y][Ly-1-x] if r == 1 else A[Lx-1-y][x]
        _rotT = partial(rotate_T, r=r, fermion=fermion)
        A_rot = jax.tree.map(_rotT, A_rot)

        if fermion and x_ is not None:  #an odd tensor at (x_, y_)
            xR_, yR_ = Ly-1-y_, x_  #(xR_,yR_): coordinate of i_ in the rotated frame
            LxR, LyR = Ly, Lx
            q_       = sys.M % 2
            print('q_ in rotate array   :', q_)
            assert r == 1
            r'''
            In the code, the swap gate is sliced with (s_i+q_i), where q_i is
            the gauge charge of the tensor at site i.
            This is equivalent to slicing with s_i and a sgn1 (-1)^q_i on the
            virtual legs crossed by pleg i.
            If q_i is odd, and the peps is rotated, the virtual legs crossed by
            i are different from the pre-rotated fPEPS. Thus, we need to get rid
            of the (-1)^q_i on the virtual legs of the pre-rotated fPEPS, and add
            (-1)^q_i for the post-rotated fPEPS. Together, this amounts to adding sgn1
            gate on virtual legs crossed by pleg i for the pre- AND post- rotated fPEPS.
            We add the sgn1 gates on the virtual legs below.
            '''
            for y in range(yR_):
                q,T = A_rot[xR_][y]
                T   = sgn1(T, i=2, s=q_) #(-1)^R
                A_rot[xR_][y] = q, T
            for x in range(xR_):
                q,T = A_rot[x][yR_]
                T   = sgn1(T, i=3, s=q_) #(-1)^D
                A_rot[x][yR_] = q, T
            r'''
            If tensor at site i has odd parity, the crossing plegs j give a phase
            (-1)^{s_j q_i}. Assuming q_i = 1, this amounts to a sgn1 gate on the
            plegs j which cross site i during the rotation.
            We add the sgn1 gates on the physical legs below.
            '''
            for x in range(xR_, LxR):
                for y in range(yR_+1, LyR):
                    q,T = A_rot[x][y]
                    if T.shape[0] == 4: #spinful
                        T   = T[[0,2,1,3],:,:,:,:]
                    T   = sgn1(T, i=0, s=q_) #(-1)^p for plegs crossing (x_,y_)
                    if T.shape[0] == 4:
                        T   = T[[0,2,1,3],:,:,:,:]
                    A_rot[x][y] = q, T
        return A_rot
#------------------------------------------------------------------------------
def mem(obj):
    return jax.tree.map(lambda a: 0 if a is None else a.nbytes/(1024**3), obj)
#----------------------------------------------
def colvec_complement(Y, r=None, method='qr'):
    r'''
    Input:
        Y   : (m,n) matrix; m > n (tall)
    Return:
        Q   : (m,:) An isometry matrix whose columns are orthogonal to the columns of Y
            i.e. Y.dag @ Q = 0
    '''
    if method == 'qr':  #only works if Y has full column rank
        Q, _    = jnp.linalg.qr(Y, mode='complete')
        r       = Y.shape[1] #assuming full column rank
        return Q[:, r:]
    elif method == 'svd':
        U, s, Vh = jnp.linalg.svd(Y, full_matrices=True)
        if r is None:
            r = int((s > 1e-8).sum())
        return U[:, r:]
#------------------------------------------------------------
def inverse_perm(flat):
    inv = [0]*len(flat)
    for i, v in enumerate(flat):
        inv[v] = i
    return tuple(inv)
#------------------------------------------------------------
def group_legs(a, axes):
    r'''
    axes: tuple of tuples, e.g. ((l1,l2), (l3,), (l4,l5,...))
    '''
    # 1) Flatten permutation as a STATIC tuple of ints
    flat = tuple(i for ax in axes for i in ax)

    # 2) Transpose with static perm
    a = jnp.transpose(a, flat)

    # 3) Build the grouped shape using Python ints (no jnp.prod)
    old_full_shape = a.shape  # tuple of Python ints
    shape = []
    old_groups = []
    m = 0
    for n in map(len, axes):
        group = old_full_shape[m:m+n]
        old_groups.append(group)
        prod = 1  #use pure python funcs
        for d in group:
            prod *= d
        shape.append(prod)
        m += n
    a = jnp.reshape(a, tuple(shape))

    # 4) Inverse permutation as tuple of ints
    perm = inverse_perm(flat)  # so transpose(flat).transpose(perm) == identity

    pipe = (tuple(old_groups), tuple(perm))
    return a, pipe
#------------------------------------------------------------
def ungroup_legs(a, pipe):
    old_groups, perm = pipe              # old_groups: tuple of tuples of ints
    orig_shape = tuple(d for g in old_groups for d in g)
    a = jnp.reshape(a, orig_shape)
    a = jnp.transpose(a, perm)
    return a
#------------------------------------------------------------
def mT(m, T, iT, order='mT'):
    r'''
    matrix tensor multiplication
    The tensor's inds order doesn't change.
    '''
    assert m.ndim == 2
    T = jnp.swapaxes(T, 0, iT)
    if order == 'mT':
        res = jnp.tensordot(m, T, [[1],[0]])
    elif order == 'Tm':
        res = jnp.tensordot(m, T, [[0],[0]])
    return jnp.swapaxes(res, 0, iT)
#------------------------------------------------------------
#################################
### Jordan-Wigner sign helper ###
#################################
r'''
The JW ordering is as this
    0-- 1-- 2-- 3
    4-- 5-- 6-- 7
    8-- 9--10--11
   12--13--14--15

s: ps[0][-1], ps[1][-1], ..., ps[-1][-1], ps[0][-2],ps[1][-2],...,ps[0][0],ps[1][0],...,ps[-1][0]
'''
def order_as_JW(ps):
    r'''
    Input:
        ps  : 2D list. ps[x][y] = occupation in (x,y) coordinate
    Return:
        v   : (Lx*Ly, Nb)
              sites are ordered as in the JW convention.
              v[0] = ps[0][-1]
              v[1] = ps[1][-1]
              ...
              v[-1] = ps[-1][0]
    '''
    Lx, Ly  = len(ps), len(ps[0])
    Nb      = ps[0][0].shape[0]
    ps      = jnp.array(ps)
    ps_JW   = jnp.flip(ps.transpose([1,0,2]), axis=0)
    return ps_JW.reshape([Lx*Ly, Nb])
#------------------------------------------------------------
def JW_perm_sign(P, s):
    r'''
    Jordan–Wigner sign for reordering modes by permutation P.
    The new i-th mode is the old P[i]-th mode.
    s' is the configuration in the new order:
        s'_i = s_P[i]

    The fermion modes are reordered as:
        s_0, s_1, ..., s_{N-1} --> s'_0, s'_1, ..., s'_{N-1}

    Input:
        P   : N-permutation. P[i] = old position of mode i (i is in the new ordering.)
        s   : 1D-list: configuration in the OLD ordering
    Return:
        sgn : 1 or -1 (int32)
              (-1)^(# of occupied inversions due to P)
    '''
    P = jnp.asarray(P)
    s = jnp.asarray(s).astype(jnp.int32)
    s = s % 2

    N = P.shape[0]
    # 1) "Where does each original mode land in the new order?"
    #    position[m] = index k such that P[k] == m
    position = jnp.empty_like(P)
    position = position.at[P].set(jnp.arange(N, dtype=P.dtype))  # inverse permutation

    # 2) Consider all pairs of original modes (i, j) with i < j.
    i_lt_j = jnp.triu(jnp.ones((N, N), dtype=bool), k=1)

    # 3) Among those pairs, pick only the occupied-occupied ones: s_i = s_j = 1.
    both_occupied = (s[:, None] & s[None, :]).astype(jnp.int32)  # 0/1

    # 4) An "inversion" happens if i<j but position[i] > position[j] in the new order.
    inverted = (position[:, None] > position[None, :]) & i_lt_j  # bool

    # 5) Count occupied inversions, take parity, map parity -> ±1.
    inv_count = jnp.sum(both_occupied * inverted)  # integer count
    parity = inv_count & 1                         # 0 (even) or 1 (odd)

    return (1 - 2 * parity).astype(jnp.int32)      # 0->+1, 1->-1
#-------------------------------------------------------------------------------
def rotate_perm(Lx_old, Ly_old, r=1):
    r'''
    Return:
        P   : the permutation due to ratation, in the JW ordering
    '''
    Lx_new, Ly_new  = Ly_old, Lx_old
    P = []
    if r == 1:
        for y_new in range(Ly_new-1,-1,-1):
            for x_new in range(Lx_new):
                x_old = y_new
                y_old = Lx_new-1-x_new
                i_old = x_old + (Ly_old-1-y_old) * Lx_old
                P.append(i_old)
    else:
        raise NotImplementedError
    return jnp.array(P)

