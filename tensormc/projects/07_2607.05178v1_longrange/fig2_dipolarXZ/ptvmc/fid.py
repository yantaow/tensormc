import time
import numpy as np
import jax
import jax.numpy as jnp
import tensormc.misc as misc
import tensormc.misc_jax as misc_j
import tensormc.src.sr as sr

abs2 = lambda x: jnp.abs(x)**2
#-----------------------------------------
def ptvmc(
        keys,
        x,  #2D list of (Nb,), config of psi
        y,  #2D list of (Nb,), config of phi
        peps,  #psi
        exact,
        SR,
        reg,
        _mcmc_psi, #sampler of psi
        _mcmc_phi, #sampler of phi
        _SL_env,
        _SL_O,
        _amp_phi,
        _descend,
        cv=-0.5, # control variate
        stp=0.1,
        cv_gd=False,
        verbose=True,
        batch=None,
        ad=False,  # Levenberg-Marquardt lagged auto-damping of reg
        reg_lo=1e-8,      # reg clamp lower bound (ad)
        reg_hi=1e-2,      # reg clamp upper bound (ad)
        I_prev=None,      # previous step's infidelity (lagged gain ratio)
        M_prev=None,      # previous step's quadratic-model prediction
    ):
    r'''
        x ~ psi^2
        y ~ phi^2
    '''
    t0  = time.time()
    env = {}
    if exact:
        keys, env['LE'], *_ = _SL_env(keys, peps, x, side='L')
    else:
        keys, x, env = _mcmc_psi(keys, peps, x)
        keys, y      = _mcmc_phi(keys, y)
    keys, env['RE'], _, epsRE, info = _SL_env(keys, peps, x, side='R')
    psi_x   = info['amp']

    keys, _, _, _, info_y = _SL_env(keys, peps, y, side='R')
    psi_y   = info_y['amp']
    phi_x   = _amp_phi(x)
    phi_y   = _amp_phi(y)
    f1_x    = phi_x/psi_x
    f2_y    = psi_y/phi_y

    P_x = abs2(psi_x) if exact else None
    P_y = abs2(phi_y) if exact else None
    F1  = jnp.average(f1_x, weights=P_x)
    F2  = jnp.average(f2_y, weights=P_y)
    F   = F1 * F2

    info['F1'] = F1
    info['F2'] = F2
    info['F_noCV'] = F

    if cv is not None:
        # Do not use CV when it's below a certain threshold
        # since it only works well when the states are already very close
        cv      = jnp.where(F.real < 0.99, 0.0, cv)
        G1_cv   = jnp.average(abs2(f1_x), weights=P_x)
        G2_cv   = jnp.average(abs2(f2_y), weights=P_y)
        F_cv    = G1_cv * G2_cv
        if verbose:
            print('F_CV=1?  :', F_cv, G1_cv, G2_cv)
            print('CV       :', cv*(F_cv - 1))
        F   += cv * (F_cv - 1)

    I   = 1 - F.real  #Infidelity
    I_noCV = float(1 - info['F_noCV'].real)  # CV-free loss: matches the SR force / quad model

    # Levenberg-Marquardt LAGGED auto-damping of reg (zero extra cost): use the FREE
    # infidelity readout of this step (I_noCV) together with the PREVIOUS step's quadratic
    # model (M_prev) and loss (I_prev) to form the gain ratio rho, then adapt reg BEFORE
    # solving. Controller: target 0.75, order 2, mult clipped to [0.5,2], safety 0.9.
    rho = float('nan')
    if ad and (M_prev is not None) and (I_prev is not None):
        denom = M_prev - I_prev
        rho   = (I_noCV - I_prev) / denom if abs(denom) > 1e-30 else (1.0 if I_noCV <= I_prev else -1.0)
        d     = 0.75 - rho
        mult  = min(max(d * abs(d) ** 2 + 1.0, 0.5), 2.0) * 0.9
        reg   = float(min(max(reg * mult, reg_lo), reg_hi))
    if verbose and ad:
        print('autodamp :', 'reg=%.3e rho=%+.3f I=%.3e' % (reg, rho, I_noCV))

    F_x = f1_x * F2

    # GRADIENT PART
    # two options for the gradients:
    # we can center using the CV value or without
    # without: use dO
    # with CV: use dF

    O   = _SL_O(peps, x, env)
    assert not cv_gd
    if cv_gd:
        # TO BE TESTED
        dF_x = F_x - F
        Fgrad   = jnp.tensordot(O.conj(), dF_x * P_x, axes=((0), (0)))
    t6  = misc_j.get_time(O)
    if SR >= 7:
        # minSR: O is the hole tensor o (2D list); pass (o, ps) tuple
        X, info_sr   = sr.sr((O, x), -F_x, reg, SR=SR, peps=peps, batch=batch)
        info_sr['NbxNp'] = (O[0][0].shape[0], -1)
    else:
        X, info_sr   = sr.sr(O, -F_x, reg, SR=SR)
        info_sr['NbxNp'] = O.shape
    info_sr['|X|']  = jnp.linalg.norm(X)
    info['F']       = F
    info['I']       = I
    info['I_noCV']  = I_noCV
    info['reg']     = reg
    info['rho']     = rho
    # This step's quadratic model M = I - 2*stp*Re<gd,X> + stp^2*Re<X,S X>, predicting next
    # step's loss; fed back as M_prev for the lagged gain ratio. (gdX/XSX from sr.sr.)
    if 'gdX' in info_sr and 'XSX' in info_sr:
        M_cur = I_noCV - 2.0 * stp * float(info_sr['gdX']) + stp * stp * float(info_sr['XSX'])
    else:
        M_cur = float('nan')
    info['M']       = M_cur
    info['p_accpt'] = env.get('p_accpt', 1)
    info['epsRE']   = epsRE
    info            = {**info, **info_sr}
    peps    = _descend(peps, X, stp)
    return keys, x, y, peps, info

