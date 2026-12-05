import numpy as np
import jax
#------------------------------------------------------------------------------
def get_RK_coeffs(K=1):
    r'''
    Get the coefficients for the Kth-order Runge-Kutta method.

    Input:
        K       : integration order (1, 2, or 4)
    Return:
        bs      : integration weights for each stage
        cs      : stage time offsets
    '''
    if K == 1:
        bs = [1]
        cs = [0]
    elif K == 2:
        bs = [0.5, 0.5]
        cs = [0, 1]
    elif K == 4:
        bs = [1/6, 2/6, 2/6, 1/6]
        cs = [0, 0.5, 0.5, 1]
    else:
        raise ValueError
    return bs, cs

