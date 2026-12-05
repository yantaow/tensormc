import tensormc.networks.fpeps.tensor as tensor
import tensormc.networks.fpeps.sparse as sp
#from tensormc.src.func import einsum
#------------------------------------------------------------------------------
def slice_p_col(cmps, ss):
    r'''
    Slice the physical indices of a whole column by its samples.

    Input:
        cmps    : a Ly-list of 5-leg tensors (only one peps is stored in memory)
        ss      : a Ly-list of (Nb,) sample legs
    Return:
        col     : a Ly-list of sample-sliced tensors
    '''
    return [tensor.slice_p(T, s) for T, s in zip(cmps, ss)]
#------------------------------------------------------------------------------
def invert_cmps(cmps):
    r'''
    Reverse a column (top<->bottom), leaving the two end tensors un-inverted.

    Input:
        cmps    : a Ly-list of column tensors
    Return:
        inv     : the reversed column (interior tensors passed through sp.invert)
    '''
    Ly  = len(cmps)
    inv = []
    for y in range(Ly-1,-1,-1):
        T = cmps[y]
        if y > 0 and y < Ly-1:
            T = sp.invert(T)
        inv.append(T)
    return inv
#------------------------------------------------------------------------------
def conj(cmps):
    r'''
    Complex-conjugate the data tensors of a charge-aware column MPS.

    Input:
        cmps    : column MPS represented by (charge, tensor) pairs
    Return:
        cmps    : conjugated column MPS
    '''
    return [(t[0], t[1].conj()) for t in cmps]
#------------------------------------------------------------------------------
def diff(cmps_0, cmps_1):
    r'''
    Scale-invariant squared distance between two (batched) columns.
        |A-B|^2 = A A.c + B B.c - 2 Re{A B.c},   returned as |A-B|^2/(|A|^2 |B|^2)

    Input:
        cmps_0  : first column (or None)
        cmps_1  : second column (or None)
    Return:
        diff    : (Nb,) scale-invariant squared distance (0 if both None)
    '''
    if cmps_0 is None and cmps_1 is None:
        return 0
    else:
        ov_00   = tensor.ZM_amp(cmps_0, conj(cmps_0), fermion=False)
        ov_11   = tensor.ZM_amp(cmps_1, conj(cmps_1), fermion=False)
        ov_01   = tensor.ZM_amp(cmps_0, conj(cmps_1), fermion=False)
        diff    = (ov_00 + ov_11 - 2 * ov_01.real)
        return diff / (ov_00 * ov_11)



