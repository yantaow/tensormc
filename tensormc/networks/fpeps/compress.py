import jax
import jax.numpy as jnp
from functools import partial
import tensormc.misc_jax as misc_j
import tensormc.networks.fpeps.tensor_unbatch as tensor
import tensormc.networks.fpeps.sparse as sp
import tensormc.networks.fpeps.cmps as cmps
from tensormc.networks.peps.batch import get_x1, get_x2


#------------------------------------------------------------------------------
def LW_compression(L, W, Psi, biter=6):
    r'''
    Variational compression of the column W times the environment L into Psi by biter alternating
    sweeps. Each sweep rescales the running bottom environment and folds the scale back into the
    returned norm; the row scan between get_x1 and get_x2 of the row operands uses jax.lax.scan.
    Unbatched.
    Input:
        L       : environment (Ly-list of (q, data))
        W       : sliced column (Ly-list of (q, data))
        Psi     : initial guess (Ly-list of (q, data))
        biter   : number of sweeps (even)
    Return:
        Psi     : compressed MPS
        nrm     : |<Psi|W L>| of the last sweep
        eps     : relative change of nrm over the last two sweeps
    '''
    assert biter % 2 == 0
    Ly      = len(L)

    def local_env_bulk(l, w, b, t):
        r'''
        Input:
            l, w : column environment and transfer tensor
            b, t : bottom and top compression environments
        Return:
            psi : effective tensor for a bulk MPS site
        '''
        l   = sp.re_silence(l, 0, 1)
        b   = sp.tensordot(b, l, [[0],[1]], 'B', 0)     #D'^3D^2
        b   = sp.tensordot(b, w, [[0,2],[2,0]], 'A', 3) #D'^2D^4
        b   = sp.tensordot(b, t, [[1,3],[0,1]], 'A', 2) #D'^3D^2
        return sp.transpose(b, [1,0,2])

    def local_env(l, w, b, t):
        r'''
        Input:
            l, w : environment and transfer tensor at a row
            b, t : optional bottom and top compression environments
        Return:
            psi : boundary or bulk effective site tensor
        '''
        if b is not None and t is not None:
            return local_env_bulk(l, w, b, t)
        elif b is None:
            l   = sp.tensordot(l, w, [[0],[0]], 'A', 1)
            return sp.tensordot(l, t, [[0,2],[0,1]], 'A', 1)
        elif t is None: #exactly same as if b is None
            l   = sp.tensordot(l, w, [[0],[0]], 'A', 1)
            return sp.tensordot(l, b, [[0,2],[0,1]], 'A', 1)

    def step(y, l, w, b, b_scale, t, bulk=False):
        r'''
        Input:
            y, l, w, t : row index and contraction operands
            b, b_scale : bottom environment and cumulative scale
            bulk : whether the row is in a homogeneous scan
        Return:
            b, b_scale, output : next environment, scale, and site data
        '''
        print('y:', y)
        psi = local_env(l, w, b, t)
        nrm = jnp.linalg.norm(psi[1])
        psi = psi[0], psi[1]/nrm    #b,t are unit-L2 now, so psi stays O(1) (no underflow)
        if bulk:
            psi, _  = sp.qr_Z2(psi)  #psi.ndim = 2 or 3 if y = 0 or > 0
            b       = tensor.BT3(b, l, w, sp.conj(psi))
            b, s    = tensor._renorm_E(b)     # keep the running bottom block O(1)
            b_scale = b_scale * s
        else:
            if y < Ly - 1:
                psi, _  = sp.qr_Z2(psi)  #psi.ndim = 2 or 3 if y = 0 or > 0
                b       = tensor.BT3(b, l, w, sp.conj(psi))
                b, s    = tensor._renorm_E(b)
                b_scale = b_scale * s
            else:
                b       = None
        return b, b_scale, (b, psi, nrm)
    ys      = list(range(Ly))

    def update(carry, k):
        r'''
        Input:
            carry : top environments, column operands, and current MPS
            k : sweep index (unused)
        Return:
            carry, nrm : reversed sweep operands and compressed norm
        '''
        TE, L, W, _ = carry
        Psi = []
        BE  = []
        ops = [(L[y], W[y], None if y == Ly-1 else TE[y+1]) for y in ys]
        y1  = max(get_x1(ops) + 1, 1)
        y2  = max(min(get_x2(ops), Ly-1), y1)

        def step_py(b, b_scale, y):  #use L, W, TE from carry
            r'''
            Input:
                b, b_scale : bottom environment and cumulative scale
                y : row index into the current sweep operands
            Return:
                b, b_scale, output : updated environment, scale, and site
            '''
            t   = None if y == Ly-1 else TE[y+1]
            l   = L[y]
            w   = W[y]
            return step(y, l, w, b, b_scale, t, bulk=False)
        b       = None
        b_scale = jnp.array(1.0, tensor._hi_real(W[0][1].dtype))
        #----- front -----
        for y in ys[:y1]:
            b, b_scale, (_, psi, nrm) = step_py(b, b_scale, y)
            Psi.append(psi)
            BE.append(b)
        #----- middle -----
        scan_start = y1
        if y2 > scan_start:
            TE_bulk = misc_j.stack_x(TE[scan_start+1:y2+1])
            L_bulk  = misc_j.stack_x(L[scan_start:y2])
            W_bulk  = misc_j.stack_x(W[scan_start:y2])
            ys_bulk = jnp.arange(start=scan_start, stop=y2)
            def step_scan(carry_b, y):
                r'''
                Input:
                    carry_b : bottom environment and cumulative scale
                    y : row index in the homogeneous bulk
                Return:
                    carry_b, output : next environment and compressed site
                '''
                b, b_scale = carry_b
                y_  = y - scan_start
                t   = misc_j.take_x(TE_bulk, y_)
                l   = misc_j.take_x(L_bulk, y_)
                w   = misc_j.take_x(W_bulk, y_)
                b, b_scale, out = step(y, l, w, b, b_scale, t, bulk=True)
                return (b, b_scale), out

            (b, b_scale), Y = jax.lax.scan(step_scan, (b, b_scale), ys_bulk)
            BE      += [misc_j.take_x(Y[0], i) for i in range(y2-scan_start)]
            Psi     += [misc_j.take_x(Y[1], i) for i in range(y2-scan_start)]
        #----- end -----
        for y in ys[y2:Ly]:
            b, b_scale, (_, psi, nrm) = step_py(b, b_scale, y)
            Psi.append(psi)
            BE.append(b)
        TE  = BE[::-1]
        L   = cmps.invert_cmps(L)
        W   = cmps.invert_cmps(W)
        Psi = cmps.invert_cmps(Psi)
        nrm = nrm.astype(b_scale.dtype) * b_scale
        return (TE, L, W, Psi), nrm

    TE, _   = tensor.SM_env(L, W, [sp.conj(t) for t in Psi], side='T')  # renormed; scale washes out
    TE[0]   = None

    Fs  = []
    res = (TE, L, W, Psi)
    for k in range(biter):  #use python loop, it's faster
        res, nrm = update(res, 0)
        Fs.append(nrm)
    _, _, _, Psi = res
    eps = jnp.linalg.norm(Fs[-1]-Fs[-2])/jnp.linalg.norm(Fs[-1])
    return Psi, Fs[-1], eps   #eps: conv error
#------------------------------------------------------------------------------
def to_form(Psi, form='A'):
    r'''
    Bring an MPS into canonical form by Z2 QR; the row scan between get_x1 and get_x2 uses
    jax.lax.scan. Psi is not normalized. Unbatched.
    Input:
        Psi     : MPS (Ly-list of (q, data))
        form    : 'A' (center at the last site) or 'B' (center at the first site)
    Return:
        Psi     : canonicalized MPS
        nrm     : |Psi|
    '''
    if form == 'B':
        Psi = cmps.invert_cmps(Psi)
    if len(Psi) == 1:
        return Psi, jnp.linalg.norm(Psi[0][1])

    sp.print_chi_mps('Psi to form:', Psi, batched=False)
    def step_py(r, y): #carry = r
        r'''
        Input:
            r : preceding QR factor, or None at the boundary
            y : MPS row index
        Return:
            r, q : next QR factor and canonical site tensor
        '''
        psi     = Psi[y]
        if r is not None:
            psi = sp.re_silence(psi, 0, 1)
            psi = sp.tensordot(r, psi, [[1],[1]], 'B', 0)
            psi = sp.swapaxes(psi, 0, 1)  #equiv to tp
        q, r    = sp.qr_Z2(psi)
        return r, q
    def step_scan(r, y): #carry = r
        r'''
        Input:
            r : preceding QR factor
            y : row index in the homogeneous MPS bulk
        Return:
            r, q : next QR factor and canonical site tensor
        '''
        y_      = y - y1
        psi     = misc_j.take_x(Psi_bulk, y_)
        psi     = sp.re_silence(psi, 0, 1)
        psi     = sp.tensordot(r, psi, [[1],[1]], 'B', 0)
        psi     = sp.swapaxes(psi, 0, 1)  #equiv to tp
        q, r    = sp.qr_Z2(psi)
        return r, q

    Psi_new = []
    Ly      = len(Psi)
    ys      = list(range(Ly-1))
    y1      = max(get_x1(Psi[:Ly-1]) + 1, 1)
    y2      = max(get_x2(Psi[:Ly-1]), y1)

    r       = None
    #----- front -----
    for y in ys[:y1]:
        r, q = step_py(r, y)
        Psi_new.append(q)
    #----- middle -----
    if y2 > y1:
        Psi_bulk = misc_j.stack_x(Psi[y1:y2])
        ys_bulk  = jnp.arange(start=y1, stop=y2)
        r, Qs    = jax.lax.scan(step_scan, r, ys_bulk)
        Psi_new += [misc_j.take_x(Qs, i) for i in range(y2-y1)]
    #----- end -----
    for y in ys[y2:Ly-1]:
        r, q = step_py(r, y)
        Psi_new.append(q)

    psi = Psi[-1]
    psi = sp.re_silence(psi, 0, 1)
    psi = sp.tensordot(r, psi, [[1],[1]], 'B', 0)
    psi = sp.swapaxes(psi, 0, 1)  #equivalent to tp

    nrm = jnp.linalg.norm(psi[1])
    Psi_new.append(psi)

    Psi = Psi_new
    if form == 'B':
        Psi = cmps.invert_cmps(Psi)
    return Psi, nrm
#------------------------------------------------------------------------------
def prepare_compress(key, W, E, Dp, side='L', fermion=False):
    r'''
    Orient the column and environment for the compression direction, apply the boundary swap-gate
    signs, and build a random B-form initial guess with bonds capped at Dp. Unbatched.
    Input:
        key     : PRNG key
        W       : sliced column (Ly-list of (q, data))
        E       : environment (Ly-list of (q, data))
        Dp      : bond dimension of the compressed environment
        side    : 'L' or 'R'
        fermion : swap-gate flag
    Return:
        key     : PRNG key
        W, E    : oriented column and environment
        WE      : random initial guess in B form
        nrm     : norm of the initial guess
    '''
    print('Compile prepare_compress(fermion={})'.format(fermion))
    Ly      = len(W)
    if side == 'L':
        if fermion:
            E = E[:1] + [(e[0], sp.sgn1(e[1], 1, w[0])) for e,w in zip(E[1:], W[1:])]
    elif side == 'R':
        W   = [sp.swapaxes(w, 0, 1) for w in W]
        W   = [sp.re_silence(w, 1, 0) for w in W]
        if fermion:
            W = W[:1] + [(w[0], sp.sgn1(w[1], 2, e[0])) for e,w in zip(E[1:], W[1:])]
    WE  = []
    for y in range(Ly):
        shp_W   = W[y][1].shape
        shp_E   = E[y][1].shape
        shp_W   = [s*t for s, t in zip(shp_W[::2], shp_W[1::2])]
        shp_E   = [s*t for s, t in zip(shp_E[::2], shp_E[1::2])]
        D       = shp_W[1]
        #assert Dp > D and Dp <= D**2

        shp     = [1, shp_W[1]//2] #WE silenced at z = 0
        if y > 0:
            Dp_d   = shp_E[1] * shp_W[2]
            Dp_d   = D if y == 1 else min(Dp_d, Dp)
            shp     += [2, Dp_d//2]
        if y < Ly-1:
            Dp_u   = shp_E[-1] * shp_W[-1]
            Dp_u   = D if y == 0 else min(Dp_u, Dp)
            shp     += [2, Dp_u//2]
        def random_func(key_):
            r'''
            Input:
                key_ : PRNG key for an initial compression tensor
            Return:
                tensor, key : random site tensor and next PRNG key
            '''
            new_key, subkey = jax.random.split(key_)
            T_  = jax.random.normal(subkey, shp, dtype=E[y][1].dtype)
            return T_, new_key
        T, key  = random_func(key) #[p,d,u]
        s       = (W[y][0] + E[y][0]) % 2
        WE.append((s, T))
    WE, nrm = to_form(WE, form='B')
    return key, W, E, WE, nrm
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dp', 'side', 'biter', 'fermion'])
def SL_compress(key, W, E, Dp, side='L', biter=10, fermion=False):
    r'''
    Compress one column times an environment into a new single-layer environment. Unbatched.
    Input:
        key     : PRNG key for the initial guess
        W       : sliced column (Ly-list of (q, data))
        E       : previous environment (Ly-list of (q, data))
        Dp      : bond dimension of the compressed environment
        side    : 'L' or 'R'
        biter   : LW_compression sweeps (even)
        fermion : swap-gate flag
    Return:
        key     : PRNG key
        WE      : compressed environment (Ly-list of (q, data)), input dtype
        nrm     : norm of W E
        eps     : LW_compression convergence error
    '''
    print('Compile SL_compress unbatched(fermion={})'.format(fermion))
    key, W, E, WE, _    = prepare_compress(key, W, E, Dp, side=side, fermion=fermion)
    WE, nrm, eps        = LW_compression(E, W, WE, biter=biter)
    return key, WE, nrm, eps
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side', 'fermion'])
def PsiWE_fidelity(Psi, W, E, side='R', fermion=False):
    r'''
    Fidelity of a compressed environment, |<Psi|W E>|^2 / (<W E|W E> <Psi|Psi>). Unbatched.
    Input:
        Psi     : compressed environment, or None
        W       : sliced column (Ly-list of (q, data))
        E       : previous environment, or None
        side    : 'L' or 'R'
        fermion : swap-gate flag
    Return:
        fid     : fidelity; 1 if Psi or E is None
    '''
    print('Compile PsiWE_fidelity()')
    if Psi is None or E is None:
        return 1

    Ly  = len(W)
    if side == 'L':
        if fermion:
            E = E[:1] + [(e[0], sp.sgn1(e[1], 1, w[0])) for e,w in zip(E[1:], W[1:])]
    elif side == 'R':
        W   = [sp.swapaxes(w, 0, 1) for w in W]
        W   = [sp.re_silence(w, 1, 0) for w in W]
        if fermion:
            W = W[:1] + [(w[0], sp.sgn1(w[1], 2, e[0])) for e,w in zip(E[1:], W[1:])]
    TE, nrm_a = tensor.SM_env(E, W, cmps.conj(Psi), side='T', fermion=False)
    Psi_WE  = TE[0][1] * nrm_a[0].astype(tensor._hi_dtype(TE[0][1].dtype)) #drop charge; fold scale
    W_dag   = cmps.conj([sp.swapaxes(w, 0, 1) for w in W])
    W_dag   = [sp.re_silence(w, 1, 0) for w in W_dag]
    E_dag   = cmps.conj(E)
    TE, nrm_b = tensor.DM_env(E, W, W_dag, E_dag, side='T', fermion=False)
    WE_WE   = TE[0][1] * nrm_b[0].astype(tensor._hi_dtype(TE[0][1].dtype)) #drop charge; fold scale
    TE, nrm_c = tensor.ZM_env(Psi, cmps.conj(Psi), side='T', fermion=False)
    Psi_Psi = TE[0][1] * nrm_c[0].astype(tensor._hi_dtype(TE[0][1].dtype)) #drop charge; fold scale

    return jnp.abs(Psi_WE)**2/(WE_WE.real*Psi_Psi.real)
#------------------------------------------------------------------------------


