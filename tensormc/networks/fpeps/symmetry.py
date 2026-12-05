r'''Spatial-symmetry reduced-coordinate bases for fermionic PEPS (Z2 swap-gate backend).

Backend-agnostic: pass the fork's Z2 module (``fpeps.Z2`` / ``fpeps.Z2``); the helpers
only touch ``Z2.to_vec``/``Z2.to_array`` + ``misc_jax`` (rotate_array / LR_invert) + numpy.
Derivation and notation for C4: ``note/fpeps/c4_fpeps``; for LR-inversion: ``note/fpeps/z2_peps``.

Each ``build_orbits_*`` returns the signed orbit-indicator data
``(Np, Ntheta, orbit_id, sign_a, inv_sq, n_frozen)`` on the thin (q,T) params; ``make_reducers``
turns it into the (group-agnostic) ``fold_O``/``expand_O``/``fold_vec``/``symmetrize_peps`` used by
the reduced natural-gradient solve. ``build_orbits(group, ...)`` dispatches on
group in {None, 'inv', 'c4', 'd4'}:

* None  -- no symmetry (identity basis, Ntheta = Np); the caller runs full-parameter VMC.
* 'inv' -- left-right vertical mirror M = LR_invert; exact involution M^2 = I, NO gauge.
* 'c4'  -- C4 rotation R with a bond sigma^z gauge R' = h o R, R'^4 = I (fundamental-domain pick).
* 'd4'  -- rotation + reflection; NOT yet derived for fermions (raises NotImplementedError).
'''
import numpy as np
import jax
import jax.numpy as jnp
import tensormc.misc_jax as misc_j
#------------------------------------------------------------------------------
def _signed_perm(peps, op, Z2):
    r'''
    Read the signed permutation induced by a peps->peps ``op`` on the thin (q,T) params,
    via a labelled-peps probe: label each param p with the value (p+1), apply op, then read
    back where every label lands and its sign. op acts as  e_src -> sign_of[src] e_{dest_of[src]}.

    Input:
        peps    : thin (q,T) fPEPS (defines the param layout)
        op      : callable peps -> peps (the symmetry action, incl. any bond gauge)
        Z2      : the fork's Z2 module (to_vec / to_array)
    Return:
        Np      : number of thin params
        dest    : (Np,) int, dest[src] = image param index
        sof     : (Np,) sign carried by each param under op
        lab_qT  : the labelled (q,T) peps (reused by callers to locate specific sites)
    '''
    Lx, Ly  = len(peps), len(peps[0])
    Np      = int(Z2.to_vec(peps).shape[0])
    lab_fat = Z2.to_array(jnp.asarray((np.arange(Np) + 1).astype(np.float64)), peps)
    lab_qT  = [[(peps[x][y][0], lab_fat[x][y]) for y in range(Ly)] for x in range(Lx)]
    v       = np.asarray(Z2.to_vec(op(lab_qT)))
    src     = np.rint(np.abs(v)).astype(np.int64) - 1
    sgn     = np.sign(v)
    assert np.array_equal(np.sort(src), np.arange(Np)), 'probe is not a permutation'
    dest = np.empty(Np, np.int64)
    dest[src] = np.arange(Np)
    sof  = np.empty(Np, np.float64)
    sof[src] = sgn
    return Np, dest, sof, lab_qT
#------------------------------------------------------------------------------
def _walk_orbits(Np, dest, sof):
    r'''
    Walk the sigma(=dest)-orbits, accumulating the sign holonomy around each closed cycle.

    Input:
        Np      : number of params
        dest    : (Np,) permutation (dest[p] = image of p)
        sof     : (Np,) per-step sign
    Return:
        orbs    : list of (cyc, hol); cyc = param indices in walk order,
                  hol = product of signs around the closed cycle (+1 or -1)
    '''
    done = np.zeros(Np, bool)
    orbs = []
    for p0 in range(Np):
        if done[p0]: continue
        cyc = []
        a = 1.0
        p = p0
        while True:
            cyc.append(p)
            done[p] = True
            an = a * sof[p]
            pn = dest[p]
            if pn == p0:
                close = an
                break
            p = pn
            a = an
        orbs.append((cyc, close))
    return orbs
#------------------------------------------------------------------------------
def _basis_from_orbits(orbs, Np, sof, free=None):
    r'''
    Signed orthonormal orbit-indicator basis: one column per orbit, entries a_theta/sqrt(n)
    with a_theta the accumulated walk sign. Orbits of holonomy < 0 carry no real invariant
    vector and are frozen (their entries stay 0). Params listed in ``free`` (e.g. the C4-fixed
    centre site) each get one identity column -- unconstrained, breaking the symmetry there but
    still a valid ansatz.

    Input:
        orbs    : list of (cyc, hol) from _walk_orbits
        Np      : number of params
        sof     : (Np,) per-step sign
        free    : set of param indices to release (one identity column each), or None
    Return:
        nid       : number of columns (= Ntheta)
        orbit_id  : (Np,) column index per param, -1 if frozen
        sign_a    : (Np,) accumulated walk sign per param
        inv_sq    : (Np,) 1/sqrt(orbit length) per param, 0 if frozen
        n_frozen  : number of frozen params
    '''
    orbit_id = -np.ones(Np, np.int64)
    sign_a = np.zeros(Np)
    inv_sq = np.zeros(Np)
    nid = 0
    n_frozen = 0
    for (cyc, hol) in orbs:
        if free is not None and cyc[0] in free:
            for p in cyc:
                orbit_id[p] = nid
                sign_a[p] = 1.0
                inv_sq[p] = 1.0
                nid += 1
            continue
        if hol < 0:
            n_frozen += len(cyc)
            continue
        w = 1.0 / np.sqrt(len(cyc))
        acc = 1.0
        for p in cyc:
            orbit_id[p] = nid
            sign_a[p] = acc
            inv_sq[p] = w
            acc = acc * sof[p]
        nid += 1
    return nid, orbit_id, sign_a, inv_sq, n_frozen
#------------------------------------------------------------------------------
def _internal_bonds(Lx, Ly):
    r'''
    List the internal bonds of the Lx x Ly lattice.
        ('H', x, y) -- bond (x,y)-(x+1,y)
        ('V', x, y) -- bond (x,y)-(x,y+1)

    Input:
        Lx, Ly  : lattice size
    Return:
        b       : list of (kind, x, y)
    '''
    b = []
    for x in range(Lx):
        for y in range(Ly):
            if x < Lx - 1: b.append(('H', x, y))
            if y < Ly - 1: b.append(('V', x, y))
    return b
#------------------------------------------------------------------------------
def _rot_bond(kind, x, y, L):
    r'''
    Image of an internal bond under the geometric C4 rotation P:(x,y)->(L-1-y,x) (CCW 90 deg,
    matching misc_jax.rotate_array r=1). A 90 deg turn swaps H<->V. Square lattice L=Lx=Ly.

    Input:
        kind    : 'H' or 'V'
        x, y    : bond anchor (LL of the bond)
        L       : lattice size (Lx=Ly)
    Return:
        bond    : (kind', x', y') of the rotated bond
    '''
    return ('V', L - 1 - y, x) if kind == 'H' else ('H', L - 2 - y, x)
#------------------------------------------------------------------------------
def _bond_orbit_reps(bonds, L):
    r'''
    One representative bond per C4 orbit. Every internal-bond orbit has length exactly 4 (a 90
    deg turn swaps H<->V and no bond midpoint sits at the centre), so the 4 rotations of the
    chosen reps tile every bond exactly once -> sigma^z on all legs = (-1)^p, cancelling the
    R^4 holonomy.

    Input:
        bonds   : list of (kind,x,y) from _internal_bonds
        L       : lattice size (Lx=Ly)
    Return:
        reps    : list of one representative bond per 4-cycle
    '''
    seen, reps = set(), []
    for b in bonds:
        if b in seen: continue
        orbit, cur = [], b
        for _ in range(4):
            orbit.append(cur)
            cur = _rot_bond(*cur, L)
        assert cur == b and len(set(orbit)) == 4, f'bond orbit of {b} is not a clean 4-cycle: {orbit}'
        seen.update(orbit)
        reps.append(b)
    return reps
#------------------------------------------------------------------------------
def _gauge_op(peps, gvec, bonds, D):
    r'''
    Amplitude-preserving bond-leg sign gauge: for each internal bond with g=-1, flip the
    charge-1 index block [D//2:] on BOTH adjacent legs. The two flips cancel on the contracted
    bond, so the physical amplitude is unchanged.

    Input:
        peps    : thin (q,T) fPEPS
        gvec    : (n_bonds,) of +-1, aligned with ``bonds``
        bonds   : list of (kind,x,y) internal bonds
        D       : bond dimension (charge-1 block starts at D//2)
    Return:
        peps'   : gauged (q,T) fPEPS (same amplitudes)
    '''
    Lx, Ly = len(peps), len(peps[0])
    h = D // 2
    T = [[np.asarray(peps[x][y][1]).copy() for y in range(Ly)] for x in range(Lx)]
    for (kind, x, y), g in zip(bonds, gvec):
        if g > 0: continue
        if kind == 'H':                                # r-leg(axis2) of (x,y) & l-leg(axis1) of (x+1,y)
            T[x][y][:, :, h:, :, :]   *= -1.0
            T[x + 1][y][:, h:, :, :, :] *= -1.0
        else:                                          # 'V': u-leg(axis4) of (x,y) & d-leg(axis3) of (x,y+1)
            T[x][y][:, :, :, :, h:]   *= -1.0
            T[x][y + 1][:, :, :, h:, :] *= -1.0
    return [[(peps[x][y][0], jnp.asarray(T[x][y])) for y in range(Ly)] for x in range(Lx)]
#------------------------------------------------------------------------------
def build_orbits_c4(peps, Z2, Lx, Ly, x_=None, y_=None, fermion=1, free_center=False):
    r'''
    C4 reduced-coordinate basis via R' = h o R with R'^4 = I; h = one bond sigma^z per C4
    bond-orbit (a fundamental-domain pick, no GF(2) solve). See note/fpeps/c4_fpeps.

    Input:
        peps        : thin (q,T) fPEPS
        Z2          : the fork's Z2 module
        Lx, Ly      : lattice size (must be square)
        x_, y_      : optional sublattice offsets forwarded to rotate_array
        fermion     : 1 for the fermionic swap-gate rotation
        free_center : if True, release the C4-fixed centre site (odd L only) from the orbit
                      basis -- one identity column per centre param
    Return:
        Np, Ntheta, orbit_id, sign_a, inv_sq, n_frozen  (Ntheta ~ Np/4, n_frozen = 0)
    '''
    assert Lx == Ly, 'C4 rotation needs a square lattice'
    L = Lx
    def _rot(p):
        r'''
        Input:
            p : fermionic PEPS tensor array
        Return:
            rotated : quarter-turn rotation with fermionic swap signs
        '''
        return misc_j.rotate_array(p, r=1, fermion=fermion, x_=x_, y_=y_)
    bonds = _internal_bonds(Lx, Ly)
    D     = peps[0][0][1].shape[2]
    Np, dest, _, _ = _signed_perm(peps, _rot, Z2)
    d4 = np.arange(Np)
    for _ in range(4): d4 = dest[d4]
    assert np.array_equal(d4, np.arange(Np)), 'perm(R)^4 != id -- not a C4 permutation'
    reps = set(_bond_orbit_reps(bonds, L))
    g    = np.array([-1.0 if b in reps else 1.0 for b in bonds])
    Np2, dest2, sof2, lab2 = _signed_perm(peps, lambda p: _gauge_op(_rot(p), g, bonds, D), Z2)
    free = None
    if free_center:
        assert Lx % 2 == 1 and Ly % 2 == 1, 'free_center needs odd L (a C4-fixed centre site)'
        cx, cy = Lx // 2, Ly // 2
        lab = np.rint(np.abs(np.asarray(lab2[cx][cy][1]))).astype(np.int64).ravel()
        free = set((lab[lab > 0] - 1).tolist())
    nid, orbit_id, sign_a, inv_sq, n_frozen = _basis_from_orbits(_walk_orbits(Np2, dest2, sof2), Np2, sof2, free)
    assert n_frozen == 0, (f'{n_frozen} frozen orbits after gauge -- the _rot_bond convention likely '
                           f'mismatches rotate_array (or use free_center on odd L); see note/fpeps/c4_fpeps.')
    tag = '  free-centre' if free_center else ''
    print('symmetry :', f"c4 fundamental-domain gauge  #flipped bonds={len(reps)}/{len(bonds)}  Ntheta={nid}{tag}")
    return Np2, nid, orbit_id, sign_a, inv_sq, n_frozen
#------------------------------------------------------------------------------
def build_orbits_inv(peps, Z2, Lx, Ly, x_=None, y_=None, fermion=1):
    r'''
    LR reduced-coordinate basis via the vertical mirror M = misc_jax.LR_invert (x -> Lx-1-x).
    M is an exact involution (M^2 = I), so NO gauge solve: length-2 orbits have holonomy +1;
    length-1 (odd-Lx centre-column) entries with sign -1 are frozen.

    Input:
        peps    : thin (q,T) fPEPS
        Z2      : the fork's Z2 module
        Lx, Ly  : lattice size
        x_, y_  : unused (kept for a uniform build_orbits_* signature)
        fermion : 1 for the fermionic mirror
    Return:
        Np, Ntheta, orbit_id, sign_a, inv_sq, n_frozen  (Ntheta ~ Np/2)
    '''
    def _mir(p):
        r'''
        Input:
            p : fermionic PEPS tensor array
        Return:
            mirrored : left-right reflection with fermionic swap signs
        '''
        return misc_j.LR_invert(p, fermion=fermion)
    Np, dest, sof, _ = _signed_perm(peps, _mir, Z2)
    assert np.array_equal(dest[dest], np.arange(Np)), 'perm(M)^2 != id -- LR_invert is not an involution here'
    nid, orbit_id, sign_a, inv_sq, n_frozen = _basis_from_orbits(_walk_orbits(Np, dest, sof), Np, sof)
    print('symmetry :', f"inv (LR mirror)  Ntheta={nid}  frozen={n_frozen}")
    return Np, nid, orbit_id, sign_a, inv_sq, n_frozen
#------------------------------------------------------------------------------
def build_orbits(group, peps, Z2, Lx, Ly, x_=None, y_=None, fermion=1, free_center=False):
    r'''
    Dispatch on the requested spatial-symmetry group.

    Input:
        group       : one of {None, 'inv', 'c4', 'd4'}; None -> identity basis (Ntheta = Np, no
                      reduction), 'd4' raises NotImplementedError (not derived for fermions)
        peps        : thin (q,T) fPEPS
        Z2          : the fork's Z2 module
        Lx, Ly      : lattice size
        x_, y_      : optional sublattice offsets forwarded to rotate_array (c4)
        fermion     : 1 for fermionic swap-gate actions
        free_center : c4 only -- release the C4-fixed centre site (odd L)
    Return:
        Np, Ntheta, orbit_id, sign_a, inv_sq, n_frozen
    '''
    if group in (None, 'none', 'None'):
        Np = int(Z2.to_vec(peps).shape[0])
        return Np, Np, np.arange(Np, dtype=np.int64), np.ones(Np), np.ones(Np), 0
    if group == 'inv':
        return build_orbits_inv(peps, Z2, Lx, Ly, x_, y_, fermion)
    if group == 'c4':
        return build_orbits_c4(peps, Z2, Lx, Ly, x_, y_, fermion, free_center)
    if group == 'd4':
        raise NotImplementedError(
            "fermionic d4 (rotation + reflection) is not derived yet: a single bond sigma^z gauge "
            "must satisfy both R'^4=I and the dihedral relation (M R')^2=I. Deferred -- use 'c4' or "
            "'inv'. See note/fpeps/c4_fpeps.")
    raise ValueError(f"unknown --group {group!r}; expected one of None/'inv'/'c4'/'d4'.")
#------------------------------------------------------------------------------
def make_reducers(orbit_id, sign_a, inv_sq, Np, Ntheta, Z2, fold=True):
    r'''
    Build the jitted reduced-coordinate maps from a signed orbit basis B (columns =
    orbit-indicator vectors, B^dag B = I; Pi = B B^dag projects onto the symmetric subspace).

    Input:
        orbit_id : (Np,) column index per param, -1 if frozen
        sign_a   : (Np,) accumulated walk sign per param
        inv_sq   : (Np,) 1/sqrt(orbit length) per param, 0 if frozen
        Np       : number of full params
        Ntheta   : number of reduced coords
        Z2       : the fork's Z2 module
        fold     : if False, fold_O/expand_O are identities (--group None baseline)
    Return:
        dict with:
            fold_O(O)       : (Nb,Np) -> (Nb,Ntheta),  O_theta = O B
            expand_O(dth)   : (Ntheta,) -> (Np,),      B dth (frozen entries -> 0)
            fold_vec(v)     : (Np,) -> (Ntheta,),      B^dag v
            expand(dth)     : (Ntheta,) -> (Np,),      B dth
            symmetrize_peps : project a (q,T) fPEPS onto the symmetric subspace (v -> B B^dag v)
            oid_j, wgt_j    : the raw scatter index / weight arrays
    '''
    oid_j = jnp.asarray(np.where(orbit_id < 0, Ntheta, orbit_id))   # frozen -> dump column Ntheta
    wgt_j = jnp.asarray(sign_a * inv_sq)                            # a_theta/sqrt(n); 0 if frozen

    @jax.jit
    def fold_vec(v):
        r'''
        Input:
            v : full parameter vector
        Return:
            reduced : vector projected onto signed orbit coordinates
        '''
        return jnp.zeros((Ntheta + 1,), v.dtype).at[oid_j].add(v * wgt_j)[:Ntheta]

    @jax.jit
    def expand(dth):
        r'''
        Input:
            dth : reduced orbit-coordinate vector
        Return:
            full : expanded vector with frozen entries zeroed
        '''
        dpad = jnp.concatenate([dth, jnp.zeros((1,), dth.dtype)])
        return dpad[oid_j] * wgt_j

    @jax.jit
    def fold_O(O):
        r'''
        Input:
            O : batched full-parameter log derivatives
        Return:
            reduced : log derivatives in orbit coordinates, or O if disabled
        '''
        if not fold:
            return O
        return jnp.zeros((O.shape[0], Ntheta + 1), O.dtype).at[:, oid_j].add(O * wgt_j[None, :])[:, :Ntheta]

    @jax.jit
    def expand_O(dth):
        r'''
        Input:
            dth : reduced parameter update
        Return:
            full : full update, or unchanged input if folding is disabled
        '''
        return dth if not fold else expand(dth)

    def symmetrize_peps(peps):
        r'''
        Input:
            peps : charge-aware PEPS parameters
        Return:
            peps : parameters projected onto the signed orbit subspace
        '''
        Lx, Ly = len(peps), len(peps[0])
        vs  = expand(fold_vec(Z2.to_vec(peps)))
        fat = Z2.to_array(vs, peps)
        return [[(peps[x][y][0], fat[x][y]) for y in range(Ly)] for x in range(Lx)]

    return {'fold_O': fold_O, 'expand_O': expand_O, 'fold_vec': fold_vec,
            'expand': expand, 'symmetrize_peps': symmetrize_peps, 'oid_j': oid_j, 'wgt_j': wgt_j}
