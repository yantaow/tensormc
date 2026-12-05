import os
os.environ["JAX_COMPILATION_CACHE_DIR"] = os.path.expanduser("jax_cache")
import jax  # import AFTER setting the env var
#  jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
#  jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
#  jax.config.update("jax_persistent_cache_enable_xla_caches", "all")
import sys
import random
import numpy as np
import scipy as sp
from itertools import combinations
import time, math, parse, pickle
import jax.numpy as jnp
import jax.profiler
import warnings
from functools import partial
from pathlib import Path
jax.config.update('jax_enable_x64', True) #enable double precision
import tensormc.misc as misc

from jax.sharding import PartitionSpec as PS
mesh    = jax.make_mesh((jax.local_device_count(),), ('batch'))
shard   = jax.sharding.NamedSharding(mesh, PS('batch'))
#------------------------------------------------------------------------------
# Model / naming convention
# -------------------------
# The sampler works in the ROTATED frame, where the interaction operator is
#
#     H_0 = -1/2 sum_{i<j} J_ij (X_i X_j + Z_i Z_j),   J_ij = 1/r_ij^3,
#
# i.e. an XX+ZZ ("XZ") coupling, acting on the Y-Neel initial state |phi>.
# This is exactly the physical dipolar XY model written in a rotated frame
# (rotate Y->Z about x), so "XZ" here refers to the operator content the code
# manipulates, while the physics is that of the dipolar XY model. All estimator
# / energy functions are named HXZ accordingly.
#------------------------------------------------------------------------------
def build_J_opp(Lx, Ly, dtype=jnp.float64):
    r'''
    Build the symmetric interaction matrix

        J[i,j] = 1/r_ij^3

    for opposite-sublattice pairs only.

    Coordinate convention:

        ps[x][y] is the spin at coordinate (x,y),
        with ps[0][0] the lower-left corner.

    Flattening convention:

        i = x*Ly + y.

    Return:
        J: shape (N, N), symmetric, diagonal zero, floating dtype.
    '''
    N = Lx * Ly
    coords = jnp.array(
        [(x, y) for x in range(Lx) for y in range(Ly)]
    )  # (N, 2), int
    i, j = jnp.triu_indices(N, k=1)
    parity = (coords[:, 0] + coords[:, 1]) % 2
    opp = parity[i] != parity[j]
    dr = (coords[i] - coords[j]).astype(dtype)
    rij = jnp.linalg.norm(dr, axis=1)
    Jij = jnp.where(opp, 1.0 / rij**3, 0.0).astype(dtype)
    J = jnp.zeros((N, N), dtype=dtype)
    J = J.at[i, j].set(Jij)
    J = J.at[j, i].set(Jij)
    return J
#------------------------------------------------------------------------------
def ps_to_s_flat_batch(ps):
    r'''
    Convert ps[x][y] to flat spin array.

    Input:
        ps: shape (Lx, Ly, Nb), entries 0 or 1.

    Convention:
        p = 0 -> s = +1
        p = 1 -> s = -1

    Return:
        ss: shape (Nb, N), entries +1 or -1.
            ss[:, x*Ly + y] corresponds to ps[x][y].
    '''
    p = jnp.array(ps)                 # (Lx, Ly, Nb)
    Lx, Ly, Nb = p.shape
    p = jnp.transpose(p, (2, 0, 1))   # (Nb, Lx, Ly)
    p = p.reshape(Nb, Lx * Ly)        # (Nb, N)
    ss = 1 - 2 * p
    return ss
#------------------------------------------------------------------------------
def s_flat_to_ps_batch(ss, Lx, Ly):
    r'''
    Convert flat spin array back to ps[x][y].

    Input:
        ss: shape (Nb, N), entries +1 or -1.

    Return:
        ps: shape (Lx, Ly, Nb), entries 0 or 1.
            ps[x,y] has shape (Nb,).
    '''
    Nb = ss.shape[0]
    p = ((1 - ss) // 2).astype(jnp.int32)  # (Nb, N)
    p = p.reshape(Nb, Lx, Ly)              # (Nb, Lx, Ly)
    p = jnp.transpose(p, (1, 2, 0))        # (Lx, Ly, Nb)
    return p
#------------------------------------------------------------------------------
def compute_A(s, J):
    r'''
    Compute

        A(s) = sum_{i<j, opposite} J_ij s_i s_j,

    where J_ij = 1/r_ij^3. Since J is symmetric,

        A(s) = 1/2 sum_i s_i (J s)_i.

    Input:
        s: shape (N,), entries +1 or -1.
        J: shape (N, N), floating dtype.

    Return:
        A: scalar, dtype same as J.
    '''
    return 0.5 * jnp.sum(s * (J @ s))
#------------------------------------------------------------------------------
def flip_s(s, i):
    r'''
    Flip one spin.

    Input:
        s: shape (N,), entries +1 or -1.
        i: site to flip.

    Return:
        s_new: shape (N,).
    '''
    return s.at[i].set(-s[i])
#------------------------------------------------------------------------------
def Yloc_i(s, i, dt, J, Lx, Ly):
    r'''
    Local estimator of Y_i for

        |psi> = (1 - i H dt)|phi>.

    Input:
        s: shape (N,), entries +1 or -1.
        i: site index, i = x*Ly + y.
        dt: time step.
        J: shape (N, N).
        Lx, Ly: lattice size.

    Return:
        yloc: complex scalar.
    '''
    x = i // Ly
    y = i % Ly

    A = compute_A(s, J)
    s_new = flip_s(s, i)
    A_new = compute_A(s_new, J)

    ratio = (1.0 + 1.0j * dt * A_new) / (1.0 + 1.0j * dt * A)

    sign = jnp.where((x + y) % 2 == 0, -1.0, 1.0)

    return sign * ratio
#------------------------------------------------------------------------------
def exact_observables(Lx, Ly, dt, J):
    r'''
    Exact non-enumerative checks for

        |psi> = (1 - i H dt)|phi>.

    These formulas use only the fact that

        |<s|psi>|^2 propto 1 + dt^2 A(s)^2,

    with

        A(s) = sum_{i<j} J_ij s_i s_j.

    Input:
        Lx: lattice length in x direction.
        Ly: lattice length in y direction.
        dt: time step.
        J: shape (N, N), symmetric, diagonal zero.

    Return:
        ZZ: shape (N, N), exact <Z_i Z_j>.
        Y: shape (N,), exact <Y_i>.
        norm: exact <psi|psi>.
        S2: exact [A^2]_0.
    '''
    N = Lx * Ly
    dt = jnp.asarray(dt, dtype=J.dtype)

    r'''
    S2 = sum_{i<j} J_ij^2.

    Since J is symmetric with zero diagonal,

        sum_{i<j} J_ij^2 = 1/2 sum_{i,j} J_ij^2.
    '''
    S2 = 0.5 * jnp.sum(J**2)
    norm = 1.0 + dt**2 * S2

    r'''
    S2_i = sum_j J_ij^2.
    '''
    S2_i = jnp.sum(J**2, axis=1)

    coords = jnp.array(
        [(x, y) for x in range(Lx) for y in range(Ly)]
    )
    eta = jnp.where((coords[:, 0] + coords[:, 1]) % 2 == 0, -1.0, 1.0)

    Y = eta * (1.0 + dt**2 * (S2 - 2.0 * S2_i)) / norm

    r'''
    For i != j,

        <Z_i Z_j> = dt^2 [s_i s_j A(s)^2]_0 / norm.

    With symmetric J,

        [s_i s_j A^2]_0 = (J @ J)_{ij}

    for i != j. The diagonal must be set to 1 exactly.
    '''
    ZZ = dt**2 * (J @ J) / norm
    ZZ = ZZ.at[jnp.diag_indices(N)].set(1.0)

    #return ZZ, Y, norm, S2
    return ZZ, Y
#------------------------------------------------------------------------------
def compute_observables(ps, dt, J):
    r'''
    MC estimates of <Z_i Z_j> and <Y_i> from samples ps ~ |phi'|^2.

    Input:
        ps: shape (Lx, Ly, Nb), entries 0 or 1.
        dt: time step.
        J: shape (N, N).

    Return:
        ZZ: shape (N, N).
        Y: shape (N,).
    '''
    Lx, Ly, Nb = ps.shape
    ss = ps_to_s_flat_batch(ps)  # (Nb, N)
    N = ss.shape[1]

    ZZ = ss.T @ ss / Nb

    def MC_Y_i(i):
        yloc = jax.vmap(lambda s: Yloc_i(s, i, dt, J, Lx, Ly))(ss)
        return jnp.mean(yloc)

    Y = jax.vmap(MC_Y_i)(jnp.arange(N))

    return ZZ, Y
#------------------------------------------------------------------------------
def phi_amp_batch(config):
    r'''
    Evaluate <config|phi> for the Y-Neel product state.

    Convention:
        config[x][y]: shape (Nb,), entries 0 or 1.
        p = 0 means Z spin +1.
        p = 1 means Z spin -1.

    Sublattice convention:
        (x+y)%2 == 0 is B sublattice, with Y = -1 at t=0.
        (x+y)%2 == 1 is A sublattice, with Y = +1 at t=0.

    Return:
        amp: shape (Nb,), complex.
    '''
    p = jnp.array(config)  # (Lx, Ly, Nb)
    Lx, Ly, Nb = p.shape
    coords = jnp.array(
        [(x, y) for x in range(Lx) for y in range(Ly)]
    )
    eta = jnp.where((coords[:, 0] + coords[:, 1]) % 2 == 0, -1, 1)
    eta = eta.reshape(Lx, Ly)

    r'''
    Single-site amplitude:

        <p_i|eta_i y> = (i eta_i)^p_i / sqrt(2).

    Here eta_i = +1 for |+y>, eta_i = -1 for |-y>.
    '''
    phase_site = jnp.where(
        p == 0,
        1.0 + 0.0j,
        1.0j * eta[:, :, None],
    )

    amp = jnp.prod(phase_site, axis=(0, 1))
    amp = amp / jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64) ** (Lx * Ly))

    return amp
#------------------------------------------------------------------------------
def compute_B(s, J, J_full, delta, Lx, Ly):
    r'''
    Compute

        B(s) = <s|H^2|phi> / <s|phi>

    for the rotated dipolar XZ Hamiltonian

        H = -1/2 sum_{i<j} J_full_ij (X_i X_j + Z_i Z_j)
            + delta sum_{i in B} (1 + Y_i)/2.

    The first-order local energy is

        E(s) = <s|H|phi>/<s|phi> = -A(s),

    where

        A(s) = sum_{i<j, opposite} J_ij s_i s_j.

    Input:
        s: shape (N,), entries +1 or -1.
        J: shape (N, N), opposite-sublattice masked dipolar coupling.
        J_full: shape (N, N), full dipolar coupling, diagonal zero.
        delta: staggered field on B sublattice.
        Lx, Ly: lattice size.

    Return:
        B: scalar, real.
    '''
    N = s.shape[0]
    delta = jnp.asarray(delta, dtype=J.dtype)
    h = J @ s
    A = 0.5 * jnp.sum(s * h)
    ii, jj = jnp.triu_indices(N, k=1)
    si = s[ii]
    sj = s[jj]
    Jij = J[ii, jj]
    Jij_full = J_full[ii, jj]
    xi = ii // Ly
    yi = ii % Ly
    xj = jj // Ly
    yj = jj % Ly
    eta_i = jnp.where((xi + yi) % 2 == 0, -1.0, 1.0)
    eta_j = jnp.where((xj + yj) % 2 == 0, -1.0, 1.0)

    r'''
    Phase ratio of the Y-Neel product state after flipping i,j:

        <s^{ij}|phi> / <s|phi> = - eta_i eta_j s_i s_j.
    '''
    R_ij = -eta_i * eta_j * si * sj

    r'''
    Fast update of A after flipping sites i,j:

        A(s^{ij}) = A(s)
                  - 2 s_i h_i
                  - 2 s_j h_j
                  + 4 J_ij s_i s_j.

    Here J is the opposite-sublattice masked coupling. Therefore the last
    term vanishes for same-sublattice pairs.
    '''
    A_ij = (
        A
        - 2.0 * si * h[ii]
        - 2.0 * sj * h[jj]
        + 4.0 * Jij * si * sj
    )

    r'''
    Pair part:

        1/2 sum_{i<j} J_full_ij [s_i s_j A(s) + R_ij A(s^{ij})].
    '''
    pair = 0.5 * jnp.sum(Jij_full * (si * sj * A + R_ij * A_ij))

    r'''
    Field part. Since B sublattice is (x+y)%2 == 0,

        delta/2 sum_{i in B} [A(s^i) - A(s)].
    '''
    ind = jnp.arange(N)
    x = ind // Ly
    y = ind % Ly
    is_B = (x + y) % 2 == 0
    A_i = A - 2.0 * s * h
    field = 0.5 * delta * jnp.sum(jnp.where(is_B, A_i - A, 0.0))
    B = pair + field
    return B
#------------------------------------------------------------------------------
def compute_q2(s, dt, J, J_full, delta, Lx, Ly):
    r'''
    Compute the second-order amplitude ratio

        q_2(s) = <s|V_2|phi> / <s|phi>

    where

        V_2 = 1 - i H dt - H^2 dt^2/2.

    With the convention used here,

        q_2(s) = 1 + i dt A(s) - dt^2 B(s)/2.

    Input:
        s: shape (N,), entries +1 or -1.
        dt: time step.
        J: shape (N, N), opposite-sublattice masked dipolar coupling.
        J_full: shape (N, N), full dipolar coupling, diagonal zero.
        delta: staggered field on B sublattice.
        Lx, Ly: lattice size.

    Return:
        q: complex scalar.
    '''
    dt = jnp.asarray(dt, dtype=J.dtype)
    A = compute_A(s, J)
    B = compute_B(s, J, J_full, delta, Lx, Ly)
    q = 1.0 + 1.0j * dt * A - 0.5 * dt**2 * B
    return q
#------------------------------------------------------------------------------
def Vphi2_amp_batch(config, dt, J, J_full, delta):
    r'''
    Evaluate <config|V_2|phi> for

        V_2 = 1 - i H dt - H^2 dt^2/2.

    For the rotated dipolar XZ problem,

        <config|V_2|phi>
        =
        <config|phi> [1 + i dt A(config) - dt^2 B(config)/2].

    Input:
        config: shape (Lx, Ly, Nb), entries 0 or 1.
        dt: time step.
        J: shape (N, N), opposite-sublattice masked dipolar coupling.
        J_full: shape (N, N), full dipolar coupling, diagonal zero.
        delta: staggered field on B sublattice.

    Return:
        amp: shape (Nb,), complex.
    '''
    config = jnp.array(config)
    Lx, Ly, Nb = config.shape
    ss = ps_to_s_flat_batch(config)
    amp_phi = phi_amp_batch(config)
    q = jax.vmap(
        lambda s: compute_q2(s, dt, J, J_full, delta, Lx, Ly)
    )(ss)
    amp = amp_phi * q
    return amp
#------------------------------------------------------------------------------
def MC_sweep_Vphi2(key, s, dt, J, J_full, delta, Lx, Ly):
    r'''
    One single-chain MCMC sweep for sampling

        s ~ |V_2 phi|^2,

    where

        V_2 = 1 - i H dt - H^2 dt^2/2.

    The target weight is

        |<s|V_2|phi>|^2
        propto
        |1 + i dt A(s) - dt^2 B(s)/2|^2.

    One sweep consists of N single-site flip attempts.

    Input:
        key: one JAX PRNGKey.
        s: shape (N,), entries +1 or -1.
        dt: time step.
        J: shape (N, N), opposite-sublattice masked dipolar coupling.
        J_full: shape (N, N), full dipolar coupling, diagonal zero.
        delta: staggered field on B sublattice.
        Lx, Ly: lattice size.

    Return:
        key, s
    '''
    N = s.shape[0]
    q = compute_q2(s, dt, J, J_full, delta, Lx, Ly)
    w = jnp.abs(q)**2

    def attempt_one_site(carry, _):
        r'''
        One single-site Metropolis attempt.
        '''
        key, s, w = carry
        key, key_site, key_acc = jax.random.split(key, 3)
        i = jax.random.randint(
            key_site,
            shape=(),
            minval=0,
            maxval=N,
        )
        s_i = s[i]
        s_new = s.at[i].set(-s_i)
        q_new = compute_q2(s_new, dt, J, J_full, delta, Lx, Ly)
        w_new = jnp.abs(q_new)**2
        ratio = w_new / w
        u = jax.random.uniform(key_acc, dtype=J.dtype)
        accept = u < jnp.minimum(1.0, ratio)
        s = jnp.where(accept, s_new, s)
        w = jnp.where(accept, w_new, w)
        return (key, s, w), None

    (key, s, w), _ = jax.lax.scan(
        attempt_one_site,
        (key, s, w),
        xs=None,
        length=N,
    )
    return key, s
#------------------------------------------------------------------------------
def MC_sweep_Vphi2_batch(keys, ps, dt, J, J_full, delta):
    r'''
    Batched MCMC sweep for sampling

        s ~ |V_2 phi|^2,

    with precomputed interaction matrices J and J_full.

    Input:
        keys: shape (Nb, 2), one PRNGKey per Markov chain.
        ps: shape (Lx, Ly, Nb), entries 0 or 1.
        dt: time step.
        J: shape (N, N), opposite-sublattice masked dipolar coupling.
        J_full: shape (N, N), full dipolar coupling, diagonal zero.
        delta: staggered field on B sublattice.

    Return:
        keys, ps
    '''
    ps = jnp.array(ps)
    Lx, Ly, Nb = ps.shape
    ss = ps_to_s_flat_batch(ps)
    keys, ss = jax.vmap(
        lambda key, s: MC_sweep_Vphi2(key, s, dt, J, J_full, delta, Lx, Ly),
        in_axes=(0, 0),
        out_axes=(0, 0),
    )(keys, ss)
    ps = s_flat_to_ps_batch(ss, Lx, Ly)
    return keys, ps
#------------------------------------------------------------------------------
def HXZ_local_Vphi2(s, dt, J, J_full, delta, Lx, Ly):
    r'''
    Local estimator of the rotated H_XZ operator for the second-order target

        |phi'> = V_2 |phi>,
        V_2 = 1 - i H dt - H^2 dt^2/2.

    The rotated H_XZ operator is

        K = -1/2 sum_{i<j} J_full_ij (X_i X_j + Z_i Z_j).

    In the Z basis,

        K_loc(s) = -1/2 sum_{i<j} J_full_ij
                   [s_i s_j + R_ij(s) q_2(s^{ij})/q_2(s)],

    where

        q_2(s) = <s|V_2|phi>/<s|phi>,

    and

        R_ij(s) = <s^{ij}|phi>/<s|phi> = - eta_i eta_j s_i s_j.

    Input:
        s: shape (N,), entries +1 or -1.
        dt: time step.
        J: shape (N, N), opposite-sublattice masked dipolar coupling.
        J_full: shape (N, N), full dipolar coupling, diagonal zero.
        delta: staggered field on B sublattice.
        Lx, Ly: lattice size.

    Return:
        Hloc: complex scalar.
    '''
    N = s.shape[0]
    q = compute_q2(s, dt, J, J_full, delta, Lx, Ly)
    ii, jj = jnp.triu_indices(N, k=1)
    si = s[ii]
    sj = s[jj]
    Jij = J_full[ii, jj]
    xi = ii // Ly
    yi = ii % Ly
    xj = jj // Ly
    yj = jj % Ly
    eta_i = jnp.where((xi + yi) % 2 == 0, -1.0, 1.0)
    eta_j = jnp.where((xj + yj) % 2 == 0, -1.0, 1.0)
    R_ij = -eta_i * eta_j * si * sj

    def q_flip_one(i, j):
        r'''
        Compute q_2(s^{ij}).
        '''
        s_new = s.at[i].set(-s[i])
        s_new = s_new.at[j].set(-s[j])
        return compute_q2(s_new, dt, J, J_full, delta, Lx, Ly)

    q_ij = jax.vmap(q_flip_one)(ii, jj)
    Hloc = -0.5 * jnp.sum(Jij * (si * sj + R_ij * q_ij / q))
    return Hloc
#------------------------------------------------------------------------------
def compute_HXZ(ps, dt, J, J_full, delta, chunk=64):
    r'''
    MC estimate of the rotated <H_XZ> from samples ps ~ |V_2 phi|^2.

    Input:
        ps: shape (Lx, Ly, Nb), entries 0 or 1.
        dt: time step.
        J: shape (N, N), opposite-sublattice masked dipolar coupling.
        J_full: shape (N, N), full dipolar coupling, diagonal zero.
        delta: staggered field on B sublattice.

    Return:
        HXZ: scalar, real MC estimate.
        Hloc: shape (Nb,), complex local estimators.
    '''
    Lx, Ly, Nb = ps.shape
    ss = ps_to_s_flat_batch(ps)
    # Process samples in chunks to bound peak memory: HXZ_local_Vphi2 builds
    # O(N^4) intermediates per sample, so a single vmap over all Nb samples
    # OOMs for large N. lax.map vmaps within each chunk and scans across them.
    Hloc = jax.lax.map(
        lambda s: HXZ_local_Vphi2(s, dt, J, J_full, delta, Lx, Ly),
        ss,
        batch_size=chunk,
    )
    HXZ = jnp.mean(Hloc)
    return HXZ.real, Hloc
#------------------------------------------------------------------------------
def exact_HXZ_dt(Lx, Ly, dt, J):
    r'''
    Exact normalized energy

        E(dt) = <phi'|H_XZ|phi'> / <phi'|phi'>

    for

        |phi'> = (1 - i dt H_XZ)|phi>,

    with rotated dipolar XZ Hamiltonian

        H_XZ = -1/2 sum_{i<j} J_ij (X_i X_j + Z_i Z_j),

    and Y-Neel initial state

        |phi> = prod_{i in A} |up_y>_i prod_{i in B} |down_y>_i.

    No expansion in dt is made after defining |phi'>.

    Since <H_XZ>_0 = 0,

        E(dt) = dt^2 <H_XZ^3>_0 / (1 + dt^2 <H_XZ^2>_0).

    The required moments are

        <H_XZ^2>_0 = sum_{i<j, opposite} J_ij^2,

        <H_XZ^3>_0 =
            -2 sum_{i<j, same} J_ij sum_k K_ik K_jk,

    where K is J restricted to opposite-sublattice bonds.

    Input:
        Lx, Ly : lattice size.
        dt     : scalar.
        J      : shape (N, N), full dipolar coupling matrix.
                 J should be symmetric and have zero diagonal.

    Return:
        E      : exact normalized energy of |phi'>.
        info   : dictionary containing H2, H3, norm.
    '''
    N = Lx * Ly
    dt = jnp.asarray(dt, dtype=J.dtype)

    # Sublattice parity eta_i = +1 on A, -1 on B.
    eta = []
    for x in range(Lx):
        for y in range(Ly):
            eta.append(1 if (x + y) % 2 == 0 else -1)
    eta = jnp.asarray(eta)

    # Masks.
    opp = eta[:, None] != eta[None, :]
    same = eta[:, None] == eta[None, :]

    eye = jnp.eye(N, dtype=bool)
    opp = opp & (~eye)
    same = same & (~eye)

    # Upper-triangle mask for i < j.
    iu = jnp.triu(jnp.ones((N, N), dtype=bool), k=1)

    # K is the opposite-sublattice part of J.
    K = jnp.where(opp, J, 0.0)

    # <H^2>_0 = sum_{i<j, opp} J_ij^2.
    H2 = jnp.sum(jnp.where(iu & opp, J**2, 0.0))

    # M_ij = sum_k K_ik K_jk.
    # This is the two-step opposite-sublattice path weight.
    M = K @ K

    # <H^3>_0 = -2 sum_{i<j, same} J_ij M_ij.
    H3 = -2.0 * jnp.sum(jnp.where(iu & same, J * M, 0.0))

    norm = 1.0 + dt**2 * H2

    E = dt**2 * H3 / norm

    info = {
        'H2': H2,
        'H3': H3,
        'norm': norm,
    }

    return E, info
#------------------------------------------------------------------------------
def exact_HXZ_second_order(Lx, Ly, dt, delta):
    r'''
    Compute the exact second-order first-step value of <H_XZ>.

    In the rotated frame, the physical H_XZ is represented by

        K = -1/2 sum_{i<j} J_ij (X_i X_j + Z_i Z_j).

    For the initial Y-Neel state with

        (x+y)%2 == 0  -> B sublattice, Y=-1,

    and staggered field

        Y = delta sum_{i in B} (1 + sigma_i^y)/2,

    the exact second-order result is

        <K>(dt) = - delta * dt^2 * S2 + O(dt^3),

    where

        S2 = sum_{i<j, opposite} J_ij^2
           = sum_{i<j, opposite} 1/r_ij^6.

    This is O(N^2) for long-range dipolar interactions.
    '''
    dt = abs(dt)
    S2 = 0.0

    for x1 in range(Lx):
        for y1 in range(Ly):
            i = x1 * Ly + y1
            p1 = (x1 + y1) % 2

            for x2 in range(Lx):
                for y2 in range(Ly):
                    j = x2 * Ly + y2
                    if j <= i:
                        continue

                    p2 = (x2 + y2) % 2

                    if p1 == p2:
                        continue

                    dx = x1 - x2
                    dy = y1 - y2
                    r2 = dx*dx + dy*dy

                    J = 1.0 / (r2**1.5)
                    S2 += J**2

    HXZ_dt2 = -delta * dt**2 * S2

    return HXZ_dt2, S2
#------------------------------------------------------------------------------
def build_J_full(Lx, Ly, dtype=jnp.float64):
    r'''
    Full dipolar coupling matrix

        J_ij = 1 / r_ij^3,   i != j,
        J_ii = 0,

    on an Lx by Ly open square lattice.

    Site index convention:

        i = x * Ly + y.

    Return:
        J: shape (N, N), symmetric.
    '''
    N = Lx * Ly

    xs = jnp.arange(Lx)
    ys = jnp.arange(Ly)
    X, Y = jnp.meshgrid(xs, ys, indexing='ij')

    coords = jnp.stack([X.reshape(-1), Y.reshape(-1)], axis=1)
    coords = coords.astype(dtype)

    dr = coords[:, None, :] - coords[None, :, :]
    r2 = jnp.sum(dr**2, axis=-1)

    eye = jnp.eye(N, dtype=bool)

    # Avoid division by zero on diagonal.
    r2_safe = jnp.where(eye, 1.0, r2)

    J = 1.0 / (r2_safe ** 1.5)
    J = jnp.where(eye, 0.0, J)

    return J.astype(dtype)
#------------------------------------------------------------------------------
def get_mcmc2_amp2(Lx, Ly, dt, J, delta, dtype=jnp.float64):
    r'''
    mcmc <z|psi(dt)> accurate at 2nd order in dt
    '''
    J_full  = build_J_full(Lx, Ly, dtype=dtype)
    _mcmc   = partial(MC_sweep_Vphi2_batch, dt=dt, J=J, J_full=J_full, delta=delta)
    _amp    = partial(Vphi2_amp_batch, dt=dt, J=J, J_full=J_full, delta=delta)
    return _mcmc, _amp
#------------------------------------------------------------------------------
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--comp', type=int, default=1)
    p.add_argument('--model', default='Rydberg')
    p.add_argument('--Lx', type=int, default=4)
    p.add_argument('--Ly', type=int, default=4)
    p.add_argument('--delta', type=float, default=19.48)
    p.add_argument('--Nb', type=int, default=1024)
    p.add_argument('--Ns', type=int, default=200)
    p.add_argument('--dt', default='0.01')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--burn', type=int, default=0)
    p.add_argument('--stps', type=int, default=50000)
    p.add_argument('--note_', default='FM')


    args    = p.parse_args()
    args.dt = complex(args.dt) if 'j' in args.dt else float(args.dt)
    globals().update(vars(args))

    if note_ == 'FM':
        delta = abs(delta)
    elif note_ == 'AFM':
        delta = -abs(delta)
    else:
        raise ValueError


    from datetime import datetime
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print('time 0   :', now)
    print('args     :', globals()['args'])
    print('backend  :', jax.default_backend())
    print('cuda core:', os.environ.get("CUDA_VISIBLE_DEVICES"))
    note    = '{}_{}x{}_dt{}_Nb{}_Ns{}_burn{}_seed{}_{}'\
            .format(model, Lx, Ly, dt, Nb, Ns, burn, seed, note_)
    if seed < 0:
        seed = random.randrange(10000)
    np.random.seed(seed)
    np.set_printoptions(precision=8, linewidth=1e10, suppress=False, threshold=1000)
    #---------------------------------------------------------------
    jax.config.update('jax_enable_x64', True)
    dtype = jnp.float64

    key = jax.random.PRNGKey(seed)
    key, key_init, key_chain = jax.random.split(key, 3)

    ps = jax.random.randint(
        key_init,
        shape=(Lx, Ly, Nb),
        minval=0,
        maxval=2,
        dtype=jnp.int32,
    )

    keys = jax.random.split(key_chain, Nb)
    J = build_J_opp(Lx, Ly, dtype=dtype)

    ZZ_exact, Y_exact = exact_observables(Lx, Ly, dt, J)
    print('Y_exact  :\n', misc.show(Y_exact.real.reshape(Lx, Ly)))

    J_full = build_J_full(Lx, Ly, dtype=dtype)
    HXZ_exact, info = exact_HXZ_dt(Lx, Ly, dt, J_full)
    HXZ_exact_dt2, _ = exact_HXZ_second_order(Lx, Ly, dt, delta)
    print('Exact rotated H_XZ for |phi_prime> = (1 - i dt H_XZ)|phi>')
    print('dt       :', dt)
    print('<HXZ>_dt :', HXZ_exact)
    print('<HXZ>_dt2:', HXZ_exact_dt2)
    #print('<H^2>_0  :', info['H2'])
    #print('<H^3>_0  :', info['H3'])
    #print('<H_XZ>_dt= (dt**2 * H3_0)/(1+dt**2*H2)')
    #print('HXZ_exact:', (dt**2 * info['H3'])/(1+dt**2*info['H2']))
    #exit()
    _mcmc   = jax.jit(partial(MC_sweep_Vphi2_batch, dt=dt, J=J, J_full=J_full, delta=delta))
    Y       = 0
    ZZ      = 0
    HXZ     = 0
    data    = []
    for k in range(1, Ns+1):
        print('-'*10, f'k{k}_' + note, '-'*10)
        keys, ps = _mcmc(keys, ps)
        ZZ_, Y_  = compute_observables(ps, dt, J)
        HXZ_, _  = compute_HXZ(ps, dt, J, J_full, delta)
        Y        += Y_
        ZZ       += ZZ_
        HXZ      += HXZ_
        print('Y_MC:\n', misc.show(Y.real.reshape(Lx,Ly)/k))
        print('HXZ_MC   :', HXZ/k)
        data     += [[k, HXZ_, HXZ/k]]
        if k % 10 == 0:
            np.savetxt('data_delta{}.out'.format(delta), np.array(data))
    print('Y_exact  :\n', misc.show(Y_exact.real.reshape(Lx, Ly)))
    ZZ_MC, Y_MC = ZZ/Ns, Y/Ns
    HXZ_MC = HXZ/Ns
    print('HXZ_MC               :', HXZ_MC)
    print('HXZ_exact_dt2        :', HXZ_exact_dt2)
    print('max|ZZ_MC - ZZ_exact|:', jnp.max(jnp.abs(ZZ_MC - ZZ_exact)))
    print('max|Y_MC - Y_exact|  :', jnp.max(jnp.abs(Y_MC - Y_exact)))
    print('Y_MC.imag max        :', jnp.max(jnp.abs(Y_MC.imag)))

