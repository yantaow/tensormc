import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tensormc.misc as misc
#------------------------------------------------------------------------------
# ED simulation of the Rydberg XY adiabatic protocol
#
# Z-basis implementation
#
# Hamiltonian:
#
# H(t) =
#   -1/2 sum_ij 1/r^3 (X_i X_j + Z_i Z_j)
#   + delta(t) sum_{i in B} (1 + Y_i)/2
#
# FM  : delta0 > 0
# AFM : delta0 < 0
#
# Output:
#   k   t   <H_XZ>   <Y_00> <Y_01> ...
#
#------------------------------------------------------------------------------
import argparse
p = argparse.ArgumentParser()

p.add_argument('--protocol', default='FM')  # FM or AFM
p.add_argument('--Lx', type=int, default=4)
p.add_argument('--Ly', type=int, default=4)
p.add_argument('--tau', type=float, default=1.45)
p.add_argument('--delta0', type=float, default=19.48)
p.add_argument('--T0', type=float, default=0.0)
p.add_argument('--T', type=float, default=0.001)
p.add_argument('--dt', type=float, default=0.001)
p.add_argument('--mode', default='exp')  # exp, linear, RK2, RK4
p.add_argument('--note_', default='')  # exp, linear, RK2, RK4
args = p.parse_args()
globals().update(vars(args))
print('args :', args)
#------------------------------------------------------------------------------
def site(x, y):
    return x * Ly + y
#------------------------------------------------------------------------------
# geometry
#------------------------------------------------------------------------------
N = Lx * Ly
coords = []
for x in range(Lx):
    for y in range(Ly):
        coords.append((x, y))
A = []
B = []
for x in range(Lx):
    for y in range(Ly):
        i = site(x, y)
        if (x + y) % 2 == 0:
            B.append(i)
        else:
            A.append(i)

pairs = []
for i in range(N):
    xi, yi = coords[i]
    for j in range(i + 1, N):
        xj, yj = coords[j]
        r = np.sqrt((xi - xj)**2 + (yi - yj)**2)
        pairs.append((i, j, 1 / r**3))

print('N      :', N)
print('dim    :', 2**N)
print('pairs  :', len(pairs))
#------------------------------------------------------------------------------
# Pauli matrices in Z basis
#------------------------------------------------------------------------------
dim = 2**N

X_ops = []
Y_ops = []
Z_ops = []

for i in range(N):
    rowsX = []
    colsX = []
    valsX = []
    rowsY = []
    colsY = []
    valsY = []
    rowsZ = []
    colsZ = []
    valsZ = []
    for s in range(dim):
        bit = (s >> i) & 1
        #------------------------------------------------------------------------------
        # Z
        rowsZ.append(s)
        colsZ.append(s)
        valsZ.append(+1 if bit == 0 else -1)
        #------------------------------------------------------------------------------
        # X
        spn = s ^ (1 << i)
        rowsX.append(spn)
        colsX.append(s)
        valsX.append(1.0)
        #------------------------------------------------------------------------------
        # Y
        rowsY.append(spn)
        colsY.append(s)

        if bit == 0:
            valsY.append(1j)
        else:
            valsY.append(-1j)

    X_ops.append(
        sp.csr_matrix((valsX, (rowsX, colsX)), shape=(dim, dim), dtype=complex)
    )

    Y_ops.append(
        sp.csr_matrix((valsY, (rowsY, colsY)), shape=(dim, dim), dtype=complex)
    )

    Z_ops.append(
        sp.csr_matrix((valsZ, (rowsZ, colsZ)), shape=(dim, dim), dtype=complex)
    )
print('built paulis')
#------------------------------------------------------------------------------
# staggered field sign
#------------------------------------------------------------------------------
if protocol == 'FM':
    delta0 = +abs(delta0)
elif protocol == 'AFM':
    delta0 = -abs(delta0)
else:
    raise ValueError("protocol must be FM or AFM")
print('delta0 :', delta0)
#------------------------------------------------------------------------------
# initial Neel state in Y basis
#
# A : |up_y>
# B : |down_y>
#
# SAME for FM and AFM
#------------------------------------------------------------------------------
up_y    = np.array([1, 1j], dtype=complex) / np.sqrt(2)
down_y  = np.array([1, -1j], dtype=complex) / np.sqrt(2)
psi     = np.array([1], dtype=complex)
for i in range(N):
    if i in A:
        v = up_y
    else:
        v = down_y
    psi = np.kron(psi, v)
psi /= np.linalg.norm(psi)
print('built initial state')
#------------------------------------------------------------------------------
# output
#------------------------------------------------------------------------------
note = f'{Lx}x{Ly}_{protocol}_dt{dt}_{mode}' + note_
fs2 = open(f'ps_{note}.out', 'w')
#------------------------------------------------------------------------------
HXZ = sp.csr_matrix((dim, dim), dtype=complex)
for i, j, J in pairs:
    HXZ +=  -0.5 * J * (X_ops[i] @ X_ops[j] + Z_ops[i] @ Z_ops[j])
I   = sp.identity(dim, dtype=complex)
HY  = sp.csr_matrix((dim, dim), dtype=complex)
#------------------------------------------------------------------------------
# time evolution
#------------------------------------------------------------------------------
for i in B:
    HY += (I + Y_ops[i]) / 2
HY  = delta0 * HY

def get_H(t):
    return HXZ + HY * np.exp(-t / tau)
#------------------------------------------------------------------------------
def rhs(psi, t):
    return -1j * (get_H(t) @ psi)
#------------------------------------------------------------------------------
def evolve_one_step(psi, t, dt, mode='RK1'):
    dt = abs(dt)

    if mode == 'exp':
        H = get_H(t)
        psi = spla.expm_multiply(-1j * H * dt, psi)
    elif mode == 'RK1':
        psi = psi + dt * rhs(psi, t)
    elif mode == 'RK2':
        k1 = rhs(psi, t)
        k2 = rhs(psi + 0.5 * dt * k1, t + 0.5 * dt)
        psi = psi + dt * k2
    elif mode == 'RK4':
        k1 = rhs(psi, t)
        k2 = rhs(psi + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rhs(psi + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rhs(psi + dt * k3, t + dt)
        psi = psi + dt * (k1 + 2*k2 + 2*k3 + k4) / 6.0
    else:
        raise ValueError("mode must be 'exp', 'linear', 'RK2', or 'RK4'")
    return psi
#------------------------------------------------------------------------------
for k in range(int(abs(T/dt))):
    t   = abs(k*dt)
    #----------------------------------------------------------------------------------------------
    # observables
    #----------------------------------------------------------------------------------------------
    Y_avg = np.zeros((Lx, Ly), dtype=float)
    for i in range(N):
        yval = np.real(np.vdot(psi, Y_ops[i] @ psi))
        x = i // Ly
        y = i % Ly
        Y_avg[x, y] = yval
    H_XZ_avg = np.real(np.vdot(psi, HXZ @ psi))
    #----------------------------------------------------------------------------------------------
    # output
    #----------------------------------------------------------------------------------------------
    output2 = [k, t, H_XZ_avg] + Y_avg.flatten().tolist()
    fs2.write('\t'.join([str(num) for num in output2]) + '\n')
    fs2.flush()
    print('-'*20, 'k{}_{}:'.format(k, note), '-'*20)
    print('t={}, <H_XZ>={}'.format(t, H_XZ_avg))
    print('Y_avg:\n', misc.show(Y_avg))
    #----------------------------------------------------------------------------------------------
    # evolve
    #----------------------------------------------------------------------------------------------
    if 'linear' in note_ and k == 0:
        psi = evolve_one_step(psi, t, dt, mode='RK1')
    else:
        psi = evolve_one_step(psi, t, dt, mode=mode)
    psi /= np.linalg.norm(psi)
print('done')
fs2.close()

