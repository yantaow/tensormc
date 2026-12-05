import numpy as np
import jax.numpy as jnp
import tensormc.misc as misc
import tensormc.misc_jax as misc_j

np.set_printoptions(precision=5, linewidth=1e10, suppress=False, threshold=200)
# ----------------------------
# Moving Gaussian impurity
# ----------------------------
def gaussian_impurity_field(Lx, Ly, R0, U0, sigma):
    r'''
    Moving Gaussian impurity U[x,y] = U0 * exp(-|r - R0|^2 / (2 sigma^2)) on integer lattice sites.
    Input:
        Lx, Ly  : lattice dimensions
        R0      : (x0, y0) impurity center
        U0      : amplitude
        sigma   : Gaussian width
    Return:
        U       : (Lx, Ly) impurity field
    '''
    x   = jnp.arange(Lx)[:, None]
    y   = jnp.arange(Ly)[None, :]
    dx  = x - R0[0]
    dy  = y - R0[1]
    r2  = dx*dx + dy*dy
    return (U0 * jnp.exp(-0.5*r2/sigma**2)).astype(jnp.float64)
# ----------------------------
def get_x(t, vmax=0.35, tau=1.0, x0=3):
    dx  = jnp.where(t < tau, vmax * (t/2 - tau/(2*jnp.pi) * jnp.sin(jnp.pi * t/tau)), vmax * (tau/2 + t - tau))
    return x0 + dx
# ----------------------------
def get_U(t, Lx, Ly, U0=-0.5, sigma=1.0, vmax=0.35, tau=1.0):
    r"""
    """
    y0  = 0.5 * (Ly-1)
    x   = get_x(t, vmax=vmax, tau=tau, x0=1)   # start near the left, drag rightward
    R   = (x, y0)
    print('R:', R)
    U   = gaussian_impurity_field(Lx, Ly, R, U0, sigma)
    return U
# ----------------------------
# Example: 12x12, static taper, horizontal drag, impurity present in GS
# ----------------------------
if __name__ == "__main__":
    Lx, Ly  = 11, 11
    U       = get_U(0, Lx, Ly, sigma=1.0)
    print('U    :', U.shape)
    print('U:\n', misc.show(U))
    ts  = np.arange(0, 5, 0.01)
    xs  = [get_x(t, vmax=0.35, tau=1.0) for t in ts]
    import matplotlib.pyplot as plt
    plt.plot(ts, xs)
    plt.xlabel('t')
    plt.ylabel('x')
    plt.show()

