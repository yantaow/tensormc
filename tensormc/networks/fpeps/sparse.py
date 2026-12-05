import jax
import jax.numpy as jnp
import tensormc.misc as misc
import tensormc.src.linalg as LA
#------------------------------------------------------------------------------
r'''
Nomenclature:
thin form (th)  : all tensor elements are non-zero, has one silenced charge leg
fat form  (fa)  : half of tensor elements are zero
split shape     : [ch_0, dat_0, ch_1, dat_1, ...]
bunch shape     : [ch_0*dat_0, ch_1*dat_1, ...]
charge shape    : [ch_0, ch_1, ...]
data shape      : [dat_0, dat_1, ...]

T_th.numel = half of T_fa.numel
'''
#------------------------------------------------------------------------------
def sgn1(t, i, s, in_='split'):
    r'''
    unbatched

    Input:
        t   : jnp array (unbatched)
        i   : a leg of t
        s   : int, 0 or 1
        in_ : input layout, 'split' or 'bunch'
    Return:
        t   : tensor with the selected charge sector multiplied by (-1)**s
    '''
    if in_ == 'split':
        i = 2 * i
    assert t.shape[i] == 2
    idx     = [slice(None)] * t.ndim
    idx[i]  = 1
    sign    = 1 - 2 * (s % 2)
    return t.at[tuple(idx)].multiply(sign)
#------------------------------------------------------------------------------
def split_shape(T):
    r'''
    unbatched
    Input:
        T       : bunch shape
    Return:
        T_split : split shape
    '''
    shpT = ()
    for d in T.shape:
        shpT += (1,1) if d == 1 else (2, d//2)
    return jnp.reshape(T, shpT)
#------------------------------------------------------------------------------
def bunch_shape(T):
    r'''
    unbatched
    Input:
        T   : split shape
    Return:
        T   : bunch shape
    '''
    assert T.ndim % 2 == 0
    return T.reshape([s*t for s, t in zip(T.shape[::2], T.shape[1::2])])
#------------------------------------------------------------------------------
def reshape_ch(T_ch):
    r'''
    unbatched

    Input:
        T_ch: an array with only charge legs

    Return:
        T   : T_ch with added new axis of dim 1 in the data leg
              split shape
              T.ndim = 2 * T_ch.ndim
    Note: useful for broadcasting
    '''
    shp = []
    for s in T_ch.shape:
        shp.extend([s, 1])
    return T_ch.reshape(shp)
#------------------------------------------------------------------------------
def slice_ch(T, mesh_ch):
    r'''
    unbatched

    Input:
        T       : split shape
        mesh_ch : a mesh defined on the charge shape
    Return:
        T_res   : split shape, sliced by the charge-shape mesh
                  T_sp.numel = T.numel//2 OR T_sp.numel = T.numel
    '''
    assert T.ndim % 2 == 0 and len(mesh_ch) == T.ndim//2
    ndim    = T.ndim//2
    sl      = []
    for i in range(ndim):
        sl.append(mesh_ch[i])
        sl.append(slice(None))

    tp  = misc.interlace(list(range(ndim)), list(range(ndim, 2*ndim)))
    T_res = T[tuple(sl)].transpose(tp)
    r'''
    Note: During numpy advanced indexing, if the advanced axes are not contiguous,
          all advanced axes are put before all the basic axes in the result array.
          The ordering within advanced axes and the basis axes themselves are preserved.
    '''
    return T_res
#------------------------------------------------------------------------------
def slice_sum(t, a, axes, s=0):
    r'''
    unbatched, fat -> thin (or thin -> thinner in the case of double silencing)

    Input:
        t       : split shape
        axes    : axes whose charge indices are to be summed, charge shape
        a       : axis silenced due to slicing sum
        s       : target sum of the indices in axes
    Return:
        t_res   : split shape, half numel as t
                  silenced in axis-a
                  If t is already silence in z, then t_sp is "double"
                    silenced in a and z
    '''
    assert a in axes
    shp_ch  = list(t.shape[::2])
    shp_ch[a] = 1
    xi      = tuple(jnp.arange(d) for d in shp_ch)
    mesh    = jnp.meshgrid(*xi, indexing='ij')
    r'''
    mesh is a list: len(mesh) = len(shp_ch)
    mesh[i] is an array with shape shp_ch for all i.
    mesh[i](e) returns the coordinate along i-th axis of the element e:
        mesh[0][x,y,z] = x
        mesh[1][x,y,z] = y
        mesh[2][x,y,z] = z
    or more abstractly:
        mesh[i][x_0, x_1, .., x_N] = x_i
    '''
    mesh[a] = (s + sum([mesh[b] for b in axes])) % 2  #in principle it should be "for b in axes except a", but mesh[a] = 0 always
    return slice_ch(t, mesh)
#------------------------------------------------------------------------------
def reindex_sum(t, a, axes, s=0):
    r'''
    unbatched, thin -> thin, don't lose numel

    Input:
        t       : split shape, already thin
        a       : the axis hosts the sum of indices in axes
                  i.e. index_value(a) = 0 or 1, means the array element is for sum = 0 + q or 1 + q
        axes    : a set of axes whose sum to s is labeled in axis-a
        q       : the shift in the sum: index_value(a) = q + sum(indices in axes)
    Return:
        t'      : same shape as t, but axis-a now indexes
                  the sum of indices in axes (which includes a)
    '''
    assert a in axes
    shp_ch  = t.shape[::2]
    xi      = tuple(jnp.arange(d) for d in shp_ch)
    mesh    = jnp.meshgrid(*xi, indexing='ij')
    mesh[a] = (s + sum([mesh[b] for b in axes])) % 2
    t       = slice_ch(t, mesh)
    return t
#------------------------------------------------------------------------------
def re_silence(t, z_old, z_new):
    r'''
    unbatched.
    split in -> split out
    set the new silent index to be z_new
    Input:
        t       : split_shape
        q       : gauge charge of t
        z_old   : old silence index (bunched) of t
        z_new   : new silence index (bunched) of t
    Return:
        t'      : split_shape, silenced at z_new
    '''
    q, t    = t
    if z_new != z_old:
        assert t.shape[2*z_new] == 2
        ndim    = t.ndim//2
        t       = reindex_sum(t, z_new, axes=tuple(range(ndim)), s=q)
        t       = jnp.swapaxes(t, 2*z_new, 2*z_old)
    return q, t
#------------------------------------------------------------------------------
def slice_fat(t, z, out='bunch'):
    r'''
    unbatched, fat -> thin

    Input:
        t   : (q, t)
              t: fat tensor.  bunch shape
              q: symmetry charge of the fat t
        z   : the sildent index of the fat t, whose charge dimension is suppressed to 1
    Return:
        t_th: thin tensor. default in bunch shape
    '''
    q, t    = t
    assert t.shape[z] > 1
    axes    = tuple(range(t.ndim))
    t       = split_shape(t)
    t_th    = slice_sum(t, z, axes, s=q)

    if out == 'bunch':
        return q, bunch_shape(t_th)
    elif out == 'split':
        return q, t_th
#------------------------------------------------------------------------------
def slice_fat_q(q, t, z, out='bunch'):
    r'''
    unbatched, fat -> thin

    Input:
        q   : symmetry charge of the fat t
        t   : fat tensor.  bunch shape
        z   : the sildent index of the fat t, whose charge dimension is suppressed to 1
    Return:
        t_th: thin tensor. default in bunch shape
    '''
    _, t_th = slice_fat((q,t), z, out=out) #drop charge
    return t_th
#------------------------------------------------------------------------------
def fill_thin_q(q, t, z, out='bunch', in_='bunch'):
    r'''
    unbatched, thin -> fat

    Input:
        q   : symmetry charge of t
        t   : thin sparse array, silenced at z
        z   : silenct index of the input thin array
    Return:
        t_fa: fat array in bunch shape
    '''
    return fill_thin((q,t), z, out=out, in_=in_)
#------------------------------------------------------------------------------
def fill_thin(t, z, out='bunch', in_='split'):
    r'''
    unbatched, thin -> fat

    Input:
        t   : (q,t)
            q : gauge charge of t -- q = 0 (1) --> valued at even (odd) total partiy
            t : thin sparse array, silenced at z
        z   : silenct index of the input thin array
    Return:
        t_fa: fat array in bunch shape
    '''
    q, t = t
    if in_ == 'split':
        t   = bunch_shape(t)

    shp_sp  = ()    #convert to split shape, silenced at z
    shp_ch  = ()    #charge shape of the post-filled t_fat
    for i in range(t.ndim):
        d   = t.shape[i]
        if i == z:
            shp_sp  += (1, d)
            shp_ch  += (2,)
        else:
            shp_sp  += (1,1) if d == 1 else (2, d//2)
            shp_ch  += (1,) if d == 1 else (2,)
    xi      = tuple(jnp.arange(d) for d in shp_ch)
    mesh    = jnp.meshgrid(*xi, indexing='ij')
    cond    = (q+sum(mesh)) % 2 == 0
    cond    = reshape_ch(cond)
    t       = t.reshape(shp_sp)
    t_fa    = jnp.where(cond, t, 0)   #t broadcasted to 2 copies at leg-z

    if out == 'bunch':
        return q, bunch_shape(t_fa)
    elif out == 'split':
        return q, t_fa
#------------------------------------------------------------------------------
def tensordot(A, B, axes, silence, z):
    r'''
    unbatched
    A = (A, qA)
    silence = (silence, z)

    Input:
        axes    : contraction axes, in numpy API
        A       : split shape, thin, silenced at ones of the contracted axes
        B       : split shape, thin, silenced at the same contracted axis as in A
        qA      : gauge charge of A
        qB      : gauge charge of B
        z       : axis of the silecned side to host the sum of the open axes of the sileced side
                  before the tensordot
                  if silence == 'A':
                      yA = z, yB = first index of openB
                  if silence == 'B':
                      yB = z, yA = first index of openA
        silence : which side hosts the silent index of AB
    Return:
        AB      : together shape, thin, tensordot of AB,
                  silence == 'A': silenced at the yA-axis of A
                  silence == 'B': silenced at the yB-axis of B
    Assumption:
        A, B    : all legs have no trivial axis
    '''
    qA, A   = A
    qB, B   = B
    #assert 1 not in A.shape and 1 not in B.shape
    assert A.ndim % 2 == 0 and B.ndim % 2 == 0
    openA   = tuple(i for i in range(A.ndim//2) if i not in axes[0])
    openB   = tuple(i for i in range(B.ndim//2) if i not in axes[1])
    cshp_AB = [2] * len(openA) + [2] * len(openB)  #assume no trivial axis
    axA_split = tuple(x for a in axes[0] for x in (2*a, 2*a + 1))
    axB_split = tuple(x for a in axes[1] for x in (2*a, 2*a + 1))
    if silence == 'A':
        yA, yB  = z, openB[0]
        A0, B0  = slice_sum(A, yA, openA, s=(qA+qB)%2), slice_sum(B, yB, openB, s=0)
        A1, B1  = slice_sum(A, yA, openA, s=(qA+qB+1)%2), slice_sum(B, yB, openB, s=1)
        zAB     = openA.index(yA)  #the silent index of the result tensor
    elif silence == 'B':
        yA, yB  = openA[0], z
        A0, B0  = slice_sum(A, yA, openA, s=0), slice_sum(B, yB, openB, s=(qA+qB)%2)
        A1, B1  = slice_sum(A, yA, openA, s=1), slice_sum(B, yB, openB, s=(qA+qB+1)%2)
        zAB     = len(openA) + openB.index(yB)  #the silent index of the result tensor
    cshp_AB[zAB] = 1
    xi      = tuple(jnp.arange(d) for d in cshp_AB)
    mesh    = jnp.meshgrid(*xi, indexing='ij')
    cond    = sum(mesh[len(openA):]) % 2 == 0 if silence == 'A' else sum(mesh[:len(openA)]) % 2 == 0
    cond    = reshape_ch(cond)
    AB0     = jnp.tensordot(A0, B0, (axA_split, axB_split))
    AB1     = jnp.tensordot(A1, B1, (axA_split, axB_split))
    return (qA+qB)%2, jnp.where(cond, AB0, AB1)  #split_shape, AB0 and AB0 broadcast-promoted to cond's shape
#------------------------------------------------------------------------------
def invert(t, in_='split'):
    r'''
    unbatched

    Input:
        t   : in bunch shape (p,..., d, u)
              OR simply (p,d) or (p,u) for which no invert
    Return:
        t'  : t with its last two legs (d, u) swapped/inverted
    '''
    assert in_ == 'split'
    return t[0], t[1].swapaxes(-1,-3).swapaxes(-2,-4)
#------------------------------------------------------------------------------
def conj(t):
    r'''
    Input:
        t       : (charge, data) tensor
    Return:
        t       : same charge and complex-conjugated data
    '''
    return t[0], t[1].conj()
#------------------------------------------------------------------------------
def transpose(t, axes=None):
    r'''
    unbatched

    does NOT support negative axis

    Input:
        t       : (q, data), split shape
        axes    : permutation of the (non-negative) charge-leg axes
    Return:
        t'      : (q, data) with legs permuted per axes (each leg = charge+data)
    '''
    axes_ = []
    for a in axes:
        assert a >= 0
        axes_ += [2*a, 2*a+1]
    return t[0], t[1].transpose(axes_)
#------------------------------------------------------------------------------
def swapaxes(t, a0, a1):
    r'''
    unbatched

    does NOT support negative axis

    Input:
        t       : (q, data), split shape
        a0, a1  : the two (non-negative) charge-leg axes to swap
    Return:
        t'      : (q, data) with axes a0 and a1 swapped (each leg = charge+data)
    '''
    assert a0 >= 0 and a1 >= 0
    return t[0], t[1].swapaxes(2*a0, 2*a1).swapaxes(2*a0+1, 2*a1+1)
#------------------------------------------------------------------------------
def qr_Z2(T):
    r'''
    unbatched

    Input:
        t   : [p,d,u] or [p,u], sparse_array. thin-split, z=0
    Return:
        q   : [p,d,u'] or [p,u'], thin-split, z = 0
        r   : [u',u], thin-split, z = 1
        psi -- 4-leg: (Nb, chi_r, Dp_d, Dp_u) = (Nb, N1, N2, N3)

          a
          |
      b---t---c  ----> a,b===t---c  = a,b===q---c'   c'---r---c
    '''
    s, T = T
    assert T.ndim == 6 or T.ndim == 4
    T0  = T[...,:1,:]  #take c = 0, charge=s
    T1  = T[...,1:,:]  #take c = 1, charge=s+1

    shp = T0.shape
    T0  = T0.reshape([-1, shp[-1]*shp[-2]])
    T1  = T1.reshape([-1, shp[-1]*shp[-2]])

    q0, r0  = LA._qr(T0)  #q0 leg ch: [s,   0], r0 leg ch: [0, 0]
    q1, r1  = LA._qr(T1)  #q1 leg ch: [s+1, 1], r1 leg ch: [1, 1]

    q   = jnp.concatenate([q0, q1], axis=1) #silent in a
    r   = jnp.concatenate([r0, r1], axis=0) #silent in c
    q   = s, q.reshape(shp[:-2] + (2, -1)) #silent at z = 0
    r   = 0, r.reshape((2, -1) + shp[-2:]) #silent at z = 1

    if False:
        if T.ndim == 6:
            qq  = re_silence(q, 0, 2)
            rr  = re_silence(r, 1, 0)
            qr  = tensordot(qq, rr, [[2],[0]], 'A', 0)
            jax.debug.print("|qr-T| = {}", jnp.linalg.norm(qr[1]-T))
        elif T.ndim == 4:
            qq  = re_silence(q, 0, 1)
            rr  = re_silence(r, 1, 0)
            qr  = tensordot(qq, rr, [[1],[0]], 'A', 0)
            jax.debug.print("|qr-T| = {}", jnp.linalg.norm(qr[1]-T))
    return q, r
#------------------------------------------------------------------------------
def slice_fat_batch(T, z, out='bunch', in_='bunch'):
    r'''
    batched, thin -> fat

    Input:
        T   : fat tensor shp = (Nb, ...). bunch shape
        Q   : (Nb,) symmetry charge of the fat T
        z   : the sildent index of the fat T
    Return:
        T_th: (Nb, ...). bunch shape with 1+z axis shp divided by 2
    '''
    assert T[1].shape[1+z] > 1
    return jax.vmap(slice_fat, (0,None,None))(T, z, out)
#------------------------------------------------------------------------------
def fill_thin_batch(T, z, out='bunch', in_='bunch'):
    r'''
    batched, fat -> thin

    Input:
        T   : thin tensor shp = (Nb, ...)
        z   : the sildent index of T
    Return:
        T_fa: (Nb, ...). bunch shape with 1+z axis filled
    '''
    return jax.vmap(fill_thin, (0,None,None,None))(T, z, out, in_)
#------------------------------------------------------------------------------
def print_chi_mps(st='', E=None, batched=True):
    r'''
    Input:
        st      : label string to print in front of the bond dimensions
        E       : list of batched thin-split array
        batched : whether E's tensors carry a leading batch axis
    Return:
        None    : prints the column bond dimensions
    '''
    if E is None:
        print(st, E)
        return
    else:
        def to_bunch_shp(shp):
            r'''
            Input:
                shp : alternating charge and data dimensions
            Return:
                dimensions : merged dimensions for each MPS leg
            '''
            return [s*t for s, t in zip(shp[::2], shp[1::2])]
        if batched:
            shps = [to_bunch_shp(t[1].shape[1:]) for t in E]
        else:
            shps = [to_bunch_shp(t[1].shape) for t in E]
        print(st, [1] + [shp[-1] for shp in shps[:-1]] + [1])


