import numpy as np
#------------------------------------------------------------------------------
def get_model(model, Lx, Ly, tp=1, q=None):
    r'''
    Tile a model's unit-cell chemical potentials and hopping coefficients.

    Input:
        model   : model name
        Lx, Ly  : lattice dimensions
        tp      : diagonal hopping for the Fermitt model
        q       : Hofstadter flux denominator
    Return:
        name    : canonical model name
        mus     : site chemical potentials
        Ks      : hopping coefficients per site
        links   : hopping directions corresponding to Ks
    '''
    t_e = None
    print('model    :', model)
    if model in ['Boson', 'bose', 'Bose']:
        name, m, mu, t_h, t_v, t_d = bose()
    elif model in ['Hof', 'Hofstadter', 'hof']:
        name, m, mu, t_h, t_v, t_d = Hofstadter(q=q)
    elif model == 'Insulator':
        name, m, mu, t_h, t_v, t_d = Insulator()
    elif model == 'Fermi':
        name, m, mu, t_h, t_v, t_d = FermiSurface()
    elif model == 'Chern':
        name, m, mu, t_h, t_v, t_d = ChernBand()
    elif model == 'Dirac':
        name, m, mu, t_h, t_v, t_d = DiracFermion()
    elif model == 'TriChern':
        name, m, mu, t_h, t_v, t_d = TriChern()
    elif model == 'Fermitt':
        name, m, mu, t_h, t_v, t_d, t_e = FermiSurface_tt(tp=tp)
    else:
        raise ValueError

    mus = []
    Ks  = []
    mx, my  = m[0], m[1]

    for x in range(Lx):
        K_col   = []
        mu_col  = []
        for y in range(Ly):
            Kx  = t_h[x % mx][y % my]
            Ky  = t_v[x % mx][y % my]
            K   = [Kx, Ky] # a K at one site
            if t_d is not None:
                K.append(t_d[x % mx][y % my])
            if t_e is not None:
                K.append(t_e[x % mx][y % my])
            K_col.append(K)
            mu_col.append(mu[x%mx][y%my])
        Ks.append(K_col)
        mus.append(mu_col)
    links = ['H0', 'V0']
    if t_d is not None:
        links += ['D+']
    if t_e is not None:
        links += ['D-']
    return name, mus, Ks, tuple(links)
#------------------------------------------------------------------------------
r'''
Model notation:
    H = sum_i mu[i] c_i^dag c_i + sum_{ij} t_{ij} c_i^\dag c_j

    m = (mx, my) mx/y is the number is sites along x/y directions in a unit cell.
    t_h     : hopping to right
    t_v     : hopping to top
    t_d     : hopping to upper right
    t_e     : hopping to upper left
    mu      : chemical potential
'''
#------------------------------------------------------------------------------
def bose():
    r'''
    Hardcore bosons with nearest-neighbor hopping.

    Input:
        None
    Return:
        name, m, mu, t_h, t_v, t_d : model name, unit cell, chemical
                                     potential, and hopping coefficients
    '''
    J   = -1
    m   = (1, 1)
    mu  = np.zeros(m)
    t_h = J * np.ones(m)
    t_v = J * np.ones(m)
    t_d = None

    name = 'Boson'
    return name, m, mu, t_h, t_v, t_d
#------------------------------------------------------------------------------
def Hofstadter(q=1):
    r'''
    phi = (p, q) = p/q.  We always take p = 1 for now.
    For phi = p/q, then are q bands, each band has Lx*Ly/q modes.
    At a filling fraction of nu, total particle number = (nu * Lx*Ly/q)

    Input:
        q       : denominator of the magnetic flux (numerator fixed at 1)
    Return:
        name, m, mu, t_h, t_v, t_d : model name, unit cell, chemical
                                     potential, and hopping coefficients
    '''
    name = 'Hof'
    J   = -1
    m   = (q, 1)
    ms  = np.arange(m[0]).reshape(m)
    mu  = np.zeros(m)
    t_h = J * np.ones(m, dtype=np.complex128)
    t_v = J * np.exp(-2*np.pi*1.j/q * ms)
    t_d = None

    name = 'Hof'

    return name, m, mu, t_h, t_v, t_d
#------------------------------------------------------------------------------
def Insulator():
    r'''
    unit cell:

    1-3
    | |
    0-2

    mu:
    -1   1
     1  -1

    Input:
        None
    Return:
        name, m, mu, t_h, t_v, t_d : model name, unit cell, chemical
                                     potential, and hopping coefficients
    '''
    m   = (2, 2)
    mu  = np.array([[1, -1], [-1, 1]])    #chemical potential
    J   = -1
    t_h = J * np.ones(m)
    t_v = J * np.ones(m)
    t_d = None #hopping to upper-right
    name = 'Insulator'

    return name, m, mu, t_h, t_v, t_d
#------------------------------------------------------------------------------
def FermiSurface():
    r'''
    Nearest-neighbor Fermi-surface hopping model.

    Input:
        None
    Return:
        name, m, mu, t_h, t_v, t_d : model name, unit cell, chemical
                                     potential, and hopping coefficients
    '''
    m   = (1, 1)

    J   = -1
    m   = (1, 1)
    mu  = np.zeros(m)
    t_h = J * np.ones(m)
    t_v = J * np.ones(m)
    t_d = None

    name = 'Fermi'
    return name, m, mu, t_h, t_v, t_d
#------------------------------------------------------------------------------
def ChernBand():
    r'''
    unit cell: (3,1)
    0-1-2

    alt unit cell: (6,1)
    0-1-2-3-4-5

    Input:
        None
    Return:
        name, m, mu, t_h, t_v, t_d : model name, unit cell, chemical
                                     potential, and hopping coefficients
    '''
    m   = (3, 1)

    J   = -1
    mu  = -(1+np.sqrt(3))/2 * np.ones(m)
    ms  = np.arange(m[0]).reshape(m)
    t_v = J * np.exp(-2*np.pi*1.j/3 * ms)
    t_h = J * np.ones(m)
    t_d = None
    name = 'Chern'

    return name, m, mu, t_h, t_v, t_d
#------------------------------------------------------------------------------
def DiracFermion():
    r'''
    Nearest-neighbor Dirac-fermion hopping model.

    Input:
        None
    Return:
        name, m, mu, t_h, t_v, t_d : model name, unit cell, chemical
                                     potential, and hopping coefficients
    '''
    m   = (2, 1)

    J   = -1
    t_h = J * np.ones(m)
    t_v = np.array([[J], [-J]])
    t_d = None
    mu  = np.zeros(m)
    name = 'Dirac'

    return name, m, mu, t_h, t_v, t_d
#------------------------------------------------------------------------------
def TriChern():
    r'''
    Pi/2 flux per triangle on a triangle lattice
        J   = -1
        m   = (1, 2)
        t_h = [[J*1.j, -J*1.j]]
        t_v = [[J,-J]]
        t_d = [[J,J]]   #t_UR
        mu  = [[mu,mu]]
        U   = [[U,U]]

    Input:
        None
    Return:
        name, m, mu, t_h, t_v, t_d : model name, unit cell, chemical
                                     potential, and hopping coefficients
    '''
    m   = (1, 2)
    J   = -1
    t_h = np.array([[J*1.j, -J*1.j]])
    t_v = np.array([[J, -J]])
    t_d = J * np.ones(m)
    mu  = np.zeros(m)
    name = 'TriChern'
    return name, m, mu, t_h, t_v, t_d
#------------------------------------------------------------------------------
def FermiSurface_tt(tp=1):
    r'''
    Fermi-surface model with diagonal hopping in both directions.

    Input:
        tp      : diagonal hopping magnitude
    Return:
        name, m, mu, t_h, t_v, t_d, t_e : model name, unit cell, chemical
                                          potential, and hopping coefficients
    '''
    m   = (1, 1)

    t   = 1
    m   = (1, 1)
    mu  = np.zeros(m)
    t_h = -t * np.ones(m)
    t_v = -t * np.ones(m)
    t_d = -tp * np.ones(m)
    t_e = -tp * np.ones(m)

    name = 'Fermitt'
    return name, m, mu, t_h, t_v, t_d, t_e

