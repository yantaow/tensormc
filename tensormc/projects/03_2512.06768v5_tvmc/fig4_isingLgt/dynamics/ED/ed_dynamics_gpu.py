r'''
ED benchmark for the 4x4 Z2 lattice gauge theory coupled to Ising/Higgs matter
(fig4_isingLgt, model lgtIsing).  Reproduces the tVMC vison-pair quench of Fig 4(a).

Model (paper H_lgt, matches tVMC local_energy_ising with h=1):
    H = - sum_i sigma^z_i - sum_p B_p - J sum_l sigma^x_{l-} X_l sigma^x_{l+} - g sum_l Z_l
    Gauss law (Qs=0):  sigma^z_i prod_{l in i} Z_l = 1   ==>   sigma^z_i = prod_{l in i} Z_l

Eliminating the matter with the Gauss law gives a LINK-ONLY reduced basis
(dim = 2^{#links}, #links = Lx(Ly-1) + (Lx-1)Ly = 24 for 4x4).  In this basis
sigma^x_{l-} X_l sigma^x_{l+} acts as a bare link flip X_l, so

    H = - sum_i prod_{l in i} Z_l      (matter, diagonal: vertex product of link Z's)
        - g sum_l Z_l                  (electric, diagonal)
        - sum_p B_p                    (magnetic: B_p flips the 4 links of plaquette p)
        - J sum_l X_l                  (matter hopping: single link flip)

Link index (little-endian bit = link index):
    vertical   V[x][y] (top link of site (x,y)):   vidx = x*(Ly-1)+y,  x in [0,Lx), y in [0,Ly-1)
    horizontal H[x][y] (right link of site (x,y)):  hidx = nV + x*Ly+y, x in [0,Lx-1), y in [0,Ly)
Z_l = 1 - 2*bit_l.

Quench (matches run.py apply_Bp_string): Z on the top links V[x][Ly//2-1] for
x in range(Lx//3, 2Lx//3) -- a single interior vertical link for 4x4 -> a vison pair
on the two plaquettes sharing it.  Z is diagonal, so the kick is a sign multiply.

Observable Bp[x][y] = <B_p>, plaquette index p = x*(Ly-1)+y  (== tVMC ps.out cols[3:],
frame = identity).  Everything here is gauge invariant / representation independent.

GS: scipy eigsh on a matrix-free LinearOperator (matvec runs on GPU via JAX).
Real-time: JAX GPU, matrix-free RK4 with fine substeps (energy conserved to ~1e-7).
'''
import os, sys, time, argparse
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator

p = argparse.ArgumentParser()
p.add_argument('--Lx', type=int,   default=4)
p.add_argument('--Ly', type=int,   default=4)
p.add_argument('--h',  type=float, default=1.0)
p.add_argument('--g',  type=float, default=0.1)
p.add_argument('--J',  type=float, default=0.1)
p.add_argument('--dt', type=float, default=0.01)   # recorded step (matches |tVMC dt|)
p.add_argument('--T',  type=float, default=3.0)
p.add_argument('--sub',type=int,   default=10)     # RK4 substeps per recorded dt
p.add_argument('--out',default='ed_ps.out')
args = p.parse_args()

Lx, Ly, h, g, J = args.Lx, args.Ly, args.h, args.g, args.J
nV     = Lx*(Ly-1)
nH     = (Lx-1)*Ly
nlink  = nV + nH
dim    = 1 << nlink
print(f'Lx,Ly {Lx},{Ly}  h,g,J {h},{g},{J}  #links {nlink}  dim 2^{nlink}={dim}', flush=True)

def vidx(x, y): return x*(Ly-1) + y            # top link of (x,y),   y in [0,Ly-1)
def hidx(x, y): return nV + x*Ly + y           # right link of (x,y), x in [0,Lx-1)

# ---- site (vertex) link lists: sigma^z_i = prod_{l in i} Z_l
site_links = []
for x in range(Lx):
    for y in range(Ly):
        ls = []
        if y < Ly-1: ls.append(vidx(x, y))     # up
        if y > 0:    ls.append(vidx(x, y-1))    # down
        if x < Lx-1: ls.append(hidx(x, y))      # right
        if x > 0:    ls.append(hidx(x-1, y))    # left
        site_links.append(ls)

# ---- plaquette masks (order p = x*(Ly-1)+y, matches tVMC ps.out)
plaq_masks = []
for x in range(Lx-1):
    for y in range(Ly-1):
        m = (1 << vidx(x, y)) | (1 << vidx(x+1, y)) | (1 << hidx(x, y)) | (1 << hidx(x, y+1))
        plaq_masks.append(m)
Np = len(plaq_masks)

# ---- kick: product of Z on the string links (diagonal sign)
kick_links = [vidx(x, Ly//2 - 1) for x in range(Lx//3, 2*Lx//3)]
kick_mask  = 0
for l in kick_links: kick_mask |= (1 << l)
print('kick links (vidx):', kick_links, flush=True)

# ---- diagonal H (numpy, via per-link bit arrays)
base = np.arange(dim, dtype=np.int64)
bits = [((base >> i) & 1).astype(np.int8) for i in range(nlink)]
n_set = np.zeros(dim, dtype=np.int16)
for b in bits: n_set += b
elec = (-g) * (nlink - 2*n_set).astype(np.float64)              # -g sum_l Z_l
matter = np.zeros(dim, dtype=np.float64)
for ls in site_links:
    par = np.zeros(dim, dtype=np.int8)
    for l in ls: par ^= bits[l]
    matter += (1 - 2*par).astype(np.float64)                    # sum_i prod Z
HE = elec - matter                                              # diagonal
kick_par = np.zeros(dim, dtype=np.int8)
for l in kick_links: kick_par ^= bits[l]
kick_sign = (1 - 2*kick_par).astype(np.float64)                 # prod Z on string
del bits, n_set, elec, matter, kick_par

# ---- all off-diagonal flips: plaquettes (coeff -h) then single links (coeff -J)
flip_masks = [np.int64(m) for m in plaq_masks] + [np.int64(1 << l) for l in range(nlink)]
flip_coef  = [-h]*Np + [-J]*nlink
Nf = len(flip_masks)

# ================================================================ GPU set-up
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
print('jax backend:', jax.default_backend(), flush=True)

HE_j = jnp.asarray(HE)
IDX  = jnp.asarray(np.stack([(base ^ m).astype(np.int32) for m in flip_masks]))   # (Nf, dim)
COEF = jnp.asarray(np.asarray(flip_coef, dtype=np.float64))
IDXP = IDX[:Np]                                                                   # plaquette gathers

@jax.jit
def Hmv(psi):
    out = HE_j * psi
    def body(k, acc):
        return acc + COEF[k] * psi[IDX[k]]
    return jax.lax.fori_loop(0, Nf, body, out)

# ---- ground state: scipy eigsh over a GPU matvec (H is real symmetric)
def mv(v):
    return np.asarray(Hmv(jnp.asarray(v.real.astype(np.float64)))).astype(np.float64)
t0 = time.time()
w, v = eigsh(LinearOperator((dim, dim), matvec=mv, dtype=np.float64), k=1, which='SA')
E0 = float(w[0])
gs = v[:, 0].astype(np.float64)
print('GS  E0 =', repr(E0), ' (', time.time()-t0, 's )', flush=True)

# ================================================================ GPU real-time
psi = jnp.asarray((gs * kick_sign).astype(np.complex128))

@jax.jit
def rk4(psi, dt):
    k1 = -1j*Hmv(psi)
    k2 = -1j*Hmv(psi + 0.5*dt*k1)
    k3 = -1j*Hmv(psi + 0.5*dt*k2)
    k4 = -1j*Hmv(psi + dt*k3)
    return psi + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

@jax.jit
def observe(psi):
    nrm = jnp.vdot(psi, psi).real
    E   = jnp.vdot(psi, Hmv(psi)).real / nrm
    Bp  = jnp.stack([jnp.vdot(psi, psi[IDXP[pp]]).real for pp in range(Np)]) / nrm
    return E, nrm, Bp

@jax.jit
def advance(psi, dt_int, nsub):
    return jax.lax.fori_loop(0, nsub, lambda i, s: rk4(s, dt_int), psi)

dt_rec = args.dt
nsub = args.sub
dt_int = dt_rec / nsub
nrec = int(round(args.T / dt_rec)) + 1
print(f'kicked E = {float(observe(psi)[0]):.8f}   (GS E0 = {E0:.8f})', flush=True)

fs = open(args.out, 'w')
t0 = time.time()
for k in range(nrec):
    E, nrm, Bp = observe(psi)
    E = float(E)
    nrm = float(nrm)
    Bp = np.asarray(Bp)
    fs.write('\t'.join(str(x) for x in ([k, k*dt_rec, E] + Bp.tolist())) + '\n')
    fs.flush()
    if k % 10 == 0:
        print(f'k{k:4d} T{k*dt_rec:6.3f}  E={E:.8f}  |psi|^2={nrm:.8f}  ({time.time()-t0:.1f}s)', flush=True)
    psi = advance(psi, dt_int, nsub)
fs.close()
print('done. wrote', args.out, 'in', time.time()-t0, 's', flush=True)
