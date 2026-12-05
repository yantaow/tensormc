import numpy as np, glob, sys
Lx=Ly=4
N=16
ed = np.loadtxt('ED/ed.out')                       # cols: k, T, E, n0..n15
avg = np.loadtxt(glob.glob('log*/avg.out')[0])  # col1=k col2=T col3=E ...
ps  = np.loadtxt(glob.glob('log*/ps.out')[0])   # col1=k col2=T col3=E col4..=X_avg (first 16 = density)

ed_E  = {int(r[0]): r[2] for r in ed}
ed_n  = {int(r[0]): r[3:3+N] for r in ed}
vm_E  = {int(r[0]): r[2] for r in avg}
vm_n  = {int(r[0]): r[3:3+N] for r in ps}

ks = sorted(set(ed_E) & set(vm_E))
print(f'{"k":>4} {"T":>6} {"E_ED":>12} {"E_tVMC":>12} {"dE":>10} {"n_RMS":>9} {"n_MAX":>9}')
maxdE=0
maxnrms=0
for k in ks:
    if k % 20 and k not in (ks[-1],): continue
    T = k*0.02
    dE = vm_E[k]-ed_E[k]
    dn = vm_n[k]-ed_n[k]
    nrms = np.sqrt(np.mean(dn**2))
    nmax=np.max(np.abs(dn))
    print(f'{k:>4} {T:>6.2f} {ed_E[k]:>12.5f} {vm_E[k]:>12.5f} {dE:>10.5f} {nrms:>9.5f} {nmax:>9.5f}')
# global metrics over all shared k
for k in ks:
    maxdE=max(maxdE, abs(vm_E[k]-ed_E[k]))
    maxnrms=max(maxnrms, np.sqrt(np.mean((vm_n[k]-ed_n[k])**2)))
print(f'\nover {len(ks)} steps:  max|dE| = {maxdE:.5f}   max density-RMS = {maxnrms:.5f}')
print('mean|dE| =', np.mean([abs(vm_E[k]-ed_E[k]) for k in ks]).round(5))
