r'''
Convert a tensormc IsingZZX PEPS pickle -> rotated ("IsingXXZ") dense state
vector .npy, replicating ED/examples/ising/peps_to_vec exactly:
  * Hadamard on every physical leg (IsingZZX -> IsingXXZ, so <Z> == <sigma^x>).
  * tensormc leg order (p,l,r,d,u) == pwesn (w=l,e=r,s=d,n=u); no transpose.
  * fuse each column along vertical (u<->d) bonds, then fuse columns along
    horizontal (r<->l) bonds; psi = T[:,0,0,0,0].
Resulting psi has axis (x,y) = x*Ly+y  (site (0,0) most significant), matching
the ed_evolve physical-axis convention.

peak memory for 5x5 D5 ~ 50 GB (run on a big-RAM host).  saves <peps>.npy.
'''
import os, sys, time, pickle, argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--peps', required=True)   # e.g. IsingZZX_5x5_D5_T0.4 (name enc. Lx,Ly)
p.add_argument('--out',  default='')       # default <peps>.npy
args = p.parse_args()

import parse as parselib
base = os.path.basename(args.peps)
res  = parselib.parse('{}_{}x{}_D{}_T{}', base)
model = res[0]
Lx = int(res[1])
Ly = int(res[2])
D = int(res[3])
T0 = float(res[4])
print(f'model={model} Lx={Lx} Ly={Ly} D={D} T0={T0}')

try:
    import jax  # needed only to unpickle jnp arrays; harmless/absent for numpy pickles
except Exception:
    pass
with open(args.peps, 'rb') as f:
    peps = pickle.load(f)
peps = [[np.asarray(peps[x][y]) for y in range(Ly)] for x in range(Lx)]

H = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.0)
peps = [[np.tensordot(H, peps[x][y], [[1], [0]]) for y in range(Ly)] for x in range(Lx)]  # rotate phys

def group(a, axes):
    flat = [i for ax in axes for i in ax]
    a = np.transpose(a, flat)
    shape, m = [], 0
    for ax in axes:
        n = len(ax)
        shape.append(int(np.prod(a.shape[m:m+n])))
        m += n
    return a.reshape(shape)

def fuse_v(b, t):                      # pwesn: contract b.n(4) with t.s(3)
    bt = np.tensordot(b, t, [[4], [3]])
    return group(bt, [[0, 4], [1, 5], [2, 6], [3], [7]])

def fuse_h(l, r):                      # pwesn: contract l.e(2) with r.w(1)
    lr = np.tensordot(l, r, [[2], [1]])
    return group(lr, [[0, 4], [1], [5], [2, 6], [3, 7]])

t0 = time.time()
row = []
for x in range(Lx):
    T = peps[x][0]
    for y in range(1, Ly):
        T = fuse_v(T, peps[x][y])
    print('col', x, 'shape', T.shape, flush=True)
    row.append(T)
T = row[0]
for x in range(1, Lx):
    T = fuse_h(T, row[x])
    print('fuse_h ->', x, 'shape', T.shape, flush=True)
psi = T[:, 0, 0, 0, 0]
print('psi shape', psi.shape, 'contract time', time.time()-t0)

nrm = np.linalg.norm(psi)
z0  = (np.array([[1., 0.], [0., -1.]]) @ psi.reshape([2, -1])).reshape(-1)
print('|psi|      =', nrm)
print('<Z>_{0,0}  =', (np.vdot(psi, z0)/np.vdot(psi, psi)).real)
out = args.out or (base + '.npy')
np.save(out, psi)
print('saved ->', out)
