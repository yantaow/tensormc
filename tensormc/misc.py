import re
import pickle
import numpy as np
import jax.numpy as jnp
import pickle
import scipy as sp
import scipy.linalg
import itertools
import cmath
import time
import copy
import itertools
####
#------------------------------------------------------------------------------
def get_x1(D, Dp):
    r'''
    Input:
        D   : bond dimension of peps
        Dp  : D' = maximal bond dimension of bMPS
    Return:
        x1  : smallest x such that Dp <= D^x
        For x >= x1, the coupling computation have uniform bdims
    '''
    if D < 1 or Dp < 1:
        raise ValueError('D and Dp must be positive')
    if D == 1:
        if Dp == 1:
            return 0
        raise ValueError('Dp cannot exceed 1 when D is 1')
    x = 0
    p = 1
    while p < Dp:
        p *= D
        x += 1
    return x
#---------------------------------------------------------------
def slice_list(lst, sl_x, sl_y):
    r'''
    Input:
        lst : 2D list
        sl_x: slice(x, x+dx)
        sl_y: slice(y, y+dy)
    Return:
        dx x dy 2D sub list
    '''
    return [r[sl_y] for r in lst[sl_x]]
#---------------------------------------------------------------
def parse(string, splitter=r'_'):
    r'''
    Split a string on the splitter characters and, for each piece, split it into a leading
    non-digit key and a trailing digit value (e.g. 'D8' -> {'D': '8'}). Pieces without a
    digit get an integer key 'iN'.
    Input:
        string  : string to parse
        splitter: character set to split on
    Return:
        param   : dict mapping each key to its digit string
    '''
    parts = re.split('['+splitter+']', string)
    param = {}
    i   = 0
    for p in parts:
        m = re.fullmatch(r'([^0-9]+)([0-9].*)', p)
        if m:
            key, val = m.groups()
            param[key] = val
        else:
            param['i{}'.format(i)] = p
            i += 1
    return param
#---------------------------------------------------------------
def plot_2D(data,
                title='2D_plot',
                vmin=None,
                vmax=None,
                save=False,
                ax=None,
                cmap='viridis',
                show_values=False,
                value_fmt="{:.2f}",
                show=False,
                ):
    r'''
    Plot a 2D array as a pcolormesh heatmap with optional in-cell values and hover annotation.
    Input:
        data        : 2D array to plot
        title       : plot title
        vmin, vmax  : color scale limits
        save        : whether to save the figure
        ax          : existing axis to draw on; None creates a new one
        cmap        : colormap
        show_values : whether to draw the numerical value in each cell
        value_fmt   : format string for the cell values
        show        : whether to call plt.show
    Return:
        ax          : the drawn axis
    '''
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    mpl.rcParams['savefig.directory'] = ''

    Lx, Ly = data.shape[0] + 1, data.shape[1] + 1
    if title is None:
        title = '<color map> {}x{}'.format(Lx, Ly)

    x_edges = np.arange(Lx - 1) + 0.5
    y_edges = np.arange(Ly - 1) + 0.5
    X, Y = np.meshgrid(x_edges, y_edges, indexing='ij')

    if vmin is None:
        vmin = np.min(data)
    if vmax is None:
        vmax = np.max(data)

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    im = ax.pcolormesh(X, Y, data, shading='auto',
                       cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_aspect('equal')
    plt.colorbar(im, ax=ax, location='left')
    ax.set_xticks(np.arange(Lx))
    ax.set_yticks(np.arange(Ly))
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(title)
    ax.grid(True, which='both', alpha=0.4)

    # ------------------------------------------------------------
    # NEW: draw numerical values in each cell
    # ------------------------------------------------------------
    if show_values:
        # choose text color based on background luminance
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        cmap_obj = mpl.cm.get_cmap(cmap)

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                rgba = cmap_obj(norm(val))
                # perceived luminance
                luminance = 0.299*rgba[0] + 0.587*rgba[1] + 0.114*rgba[2]
                text_color = 'black' if luminance > 0.5 else 'white'

                ax.text(i + 0.5, j + 0.5,
                        value_fmt.format(val),
                        ha='center', va='center',
                        fontsize=8,
                        color=text_color)
    # ------------------------------------------------------------
    # Hover annotation (unchanged)
    # ------------------------------------------------------------
    import mplcursors
    annot = ax.annotate("", xy=(0, 0), xytext=(5, 5),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"),
                        arrowprops=dict(arrowstyle="->"),
                        zorder=10)
    annot.set_visible(False)

    def on_hover(event):
        if event.inaxes != ax:
            return
        x, y = event.xdata, event.ydata
        xi = int(np.floor(x))
        yi = int(np.floor(y))
        if 0 <= xi < data.shape[0] and 0 <= yi < data.shape[1]:
            val = data[xi, yi]
            annot.xy = (x, y)
            annot.set_text(f"P[{xi},{yi}] = {val:.3f}")
            annot.set_visible(True)
            fig.canvas.draw_idle()
        else:
            annot.set_visible(False)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_hover)

    if show:
        plt.show()
    if save:
        fig.savefig(title, bbox_inches='tight')

    return ax
#------------------------------------------------------------
def pad_to_tab(s: str, n: int, tab: int) -> str:
    r'''
    Pad or truncate a string to the target width n * tab.
    Input:
        s       : string to pad
        n       : number of tab stops
        tab     : characters per tab stop
    Return:
        s       : padded/truncated string of width at most n * tab
    '''
    target = n * tab
    return (s[:target]) if len(s) >= target else (s + ' ' * (target - len(s)))
#------------------------------------------------------------
def print_t(t, st, n=2, tab=4):
    r'''
    Print a value with a tab-padded label.
    Input:
        t       : value to print
        st      : label
        n       : number of tab stops for the label
        tab     : characters per tab stop
    '''
    st  = pad_to_tab(st + ' t', n, tab)
    print(st, ':', f'{t:.4g}')
#------------------------------------------------------------
def interlace(A, B):
    r'''
    Given two vectors A, B of equal length.
    A: [a0, a1, a2, ...]
    B: [b0, b1, b2, ...]

    Return [a0, b0, a1, b1, a2, b2, ...]
    '''
    return np.column_stack((A, B)).ravel()
#------------------------------------------------------------
def to_base_N(x, N, length=None, use_gp=False):
    r'''
    The most sigficiant digit is the left-most digit

    Optionally, use the gmpy2 package, written in C
    r'''
    assert x >= 0
    if not use_gp:
        digits = []
        while x > 0:
            q, r = divmod(x, N)
            digits.insert(0, str(r))
            x = q
        base_N = ''.join(digits) or '0'
        if length is not None:
            base_N = base_N.zfill(length)
        return [int(j) for j in base_N]
    else:
        import gmpy2
        return gmpy2.mpz(x).digits(N)  #a string
#------------------------------------------------------------
def reshape_int(x, shape, verbose=True):
    r'''
    Input:  x       : an integer  with 0 <= x < np.prod(shape)
            shape   : a list, with length n

    return tuple (i0,i1,i2,...,i_{-1}) such that
        x = i0 * shape[1] * shape[2] * shape[3]... + i1*shape[2]*shape[3]*... + i_{-1}
        where i0 < shape[0], i1 < shape[1], i2< shape[2], ..., i_{-1} < shape[-1]

        i.e. 'C'-index: the last index changing fastest,
        and the first index changing slowest.
        This is the default of numpy reshape.
    r'''
    assert type(x) == int, type(x)
    #You can simply do: (There is a faster way, I know.. I know..)
    l   = np.reshape(list(range(np.prod(shape))), shape)
    return [i.item() for i in np.where(l == x)]
#-------------------------------------------------------------------------------
def print_link(ns):
    r'''
    Input:
        ns : [Lx, Ly, 2] an array of variables on links
    r'''
    Lx  = len(ns)
    Ly  = len(ns[0])
    i   = 0  #the sample index in Nb that gets printed
    for y in range(Ly - 1, -1, -1):
        print(" "*5+"|       "*Lx)
        print(" "*5+("{:<3d}     "*Lx)
               .format(*[int(t[1][i]) for t in [p[y] for p in ns]]))
        print(" "*5+"|       "*Lx)
        print("{:^3d}--".format(0) + (" --{:^3d}--" * (Lx)
               ).format(*[int(t[0][i]) for t in [p[y] for p in ns]]))

    print(" "*5+"|       "*Lx)
    print(" "*5+("{:<3d}     "*Lx)
           .format(*[0 for t in [p[Ly-1] for p in ns]]))
#-------------------------------------------------------------------------------
def print_chi(peps, i0=0, use_left=False):
    r'''
    i0 = -1 for 6-leg tensors
    i0 = 0 for 5-leg tensors
    i1 = 1 for 4-leg tesnors

    use left leg if use_left, else use right leg
    r'''
    Lx, Ly  = len(peps), len(peps[0])
    shps    = []
    for x in range(Lx):
        col = []
        for y in range(Ly):
            if isinstance(peps[x][y], tuple):
                shp = peps[x][y][1].shape
            else:
                shp = peps[x][y].shape
            col.append(shp)
        shps.append(col)

    if use_left:
        assert False
        print(" "*7+("{:<3d}     "*Lx)
               .format(*[t.shape[4-i0] for t in [p[Ly-1] for p in peps]]))
        print(" "*7+"|       "*Lx)
        for y in range(Ly - 1, -1, -1):
            print(("--{:^3d}-- "*Lx).format(*[t.shape[1-i0] for t in [p[y] for p in peps]]) \
                    +"--{:^3d}".format(peps[-1][y].shape[2-i0]))
            print(" "*7+"|       "*Lx)
            print(" "*7+("{:<3d}     "*Lx)
                   .format(*[t.shape[3-i0] for t in [p[y] for p in peps]]))
            print(" "*7+"|       "*Lx)
    else:
        print(" "*5+("{:<3d}     "*Lx)
               .format(*[t[4-i0] for t in [p[Ly-1] for p in shps]]))
        print(" "*5+"|       "*Lx)
        for y in range(Ly - 1, -1, -1):
            print("{:^3d}--".format(shps[0][y][1-i0]) + (" --{:^3d}--" * (Lx)
                   ).format(*[t[2-i0] for t in [p[y] for p in shps]]))
            print(" "*5+"|       "*Lx)
            print(" "*5+("{:<3d}     "*Lx)
                   .format(*[t[3-i0] for t in [p[y] for p in shps]]))
            print(" "*5+"|       "*Lx)
#------------------------------------------------------------
def normalized_random(shape, dist='uniform', dtype=np.float64):
    r'''
    if dtype is jnp.float64, also works well
    '''
    if dist == 'uniformP' or dist == 'uniform':
        tensor = np.random.random(shape)
        if np.dtype(dtype).kind == 'c':
            tensor = tensor + 1j * np.random.random(shape)
    elif dist == 'uniformNP':
        tensor = np.random.uniform(-1,1,size=shape)
        if np.dtype(dtype).kind == 'c':
            tensor = tensor + 1j * np.random.uniform(-1,1,size=shape)
    elif dist == 'gaussian':
        tensor = np.random.normal(size=shape)
        if np.dtype(dtype).kind == 'c':
            tensor = tensor + 1j * np.random.normal(size=shape)
    elif dist == 'gaussianP':
        tensor = np.random.normal(size=shape)
        if np.dtype(dtype).kind == 'c':
            tensor = tensor + 1j * np.random.normal(size=shape)
        tensor  = np.abs(tensor)
    else:
        print('WARN: unspecified dist in normalized_random(). Use uniformP')
        return normalized_random(shape, dist='uniform', dtype=dtype)
    return tensor/np.linalg.norm(tensor)
#------------------------------------------------------------
def qr_li(A, cutoff=1e-14):
    r'''
    Do qr and eliminate nearly linearly depenedent columns
    r'''
    #A@P = Q@R, where P is a permutation matrix
    #s.t. |r11|>=|r22|>=...>=|rnn|
    Q, R, P = scipy.linalg.qr(A, mode='economic', pivoting=True)
    diag = np.abs(np.diag(R))**2
    keep = diag/np.sum(diag) > cutoff
    #keep = np.abs(np.diag(R)) > cutoff
    assert len(keep) == R.shape[0]
    Q   = Q[:, keep]
    R   = R[keep, :]
    R   = R[:, invertseq(P)]
    q, R = scipy.linalg.qr(R, mode='economic', pivoting=False)
    return Q @ q, R
#------------------------------------------------------------
def unique_qr(A):
    r'''
    Return Q@R = A such that the diagonal of R is real-positive
    r'''
    Q, R = np.linalg.qr(A)
    phase = np.diag([get_phase(r) for r in np.diag(R)])
    phase_inv = np.diag([1./get_phase(r) for r in np.diag(R)])

    Q = Q @ phase
    R = phase_inv @ R
    #assert np.linalg.norm(Q@R- A)/np.linalg.norm(A) < 1e-10
    if np.linalg.norm(Q@R- A)/np.linalg.norm(A) > 1e-10:
        print('WARN     : unique_qr failed!!!')
        print('|QR-A|   :', np.linalg.norm(Q@R- A))
        print('|A|      :', np.linalg.norm(A))

    return Q, R
#-------------------------------------------------------------------------------
def show(A):
    r'''
    returns an array such that when printed, has A[0][0] at bottom left,
    and A[-1][-1] at upper right.
    r'''
    A = np.asarray(A)
    if A.ndim == 2:
        return np.flip(A, axis=1).T
    else:
        return []
#------------------------------------------------------------------------------
def save_wf(k, tns, T0, ps=None, *, save=1, states_dir=None, prefix='', suffix='', dt=0):
    r'''
    Save the network tensors to a timestamped .npz checkpoint.
    Input:
        k           : step index
        tns         : network tensors (PEPS, fPEPS, or MPS)
        T0          : time origin
        ps          : unused; kept for signature compatibility
        save        : save every `save` steps; 0 disables saving
        states_dir  : checkpoint directory
        prefix      : filename prefix, e.g. note_1 + '_'
        suffix      : filename suffix, e.g. '_' + note_2
        dt          : time step; 0 omits the time tag from the filename
    Return:
        None
    '''
    if save > 0 and k % save == 0:
        tpart = f'_T{T0+k*abs(dt):.3f}' if dt else ''
        with open(states_dir/(prefix + f'k{k}' + tpart + suffix + '.npz'), 'wb') as f:
            pickle.dump(tns, f)
#------------------------------------------------------------------------------
def output(k, ps, info, fs, fs2, t1, T0=0, *, dt=0, Lx=None, Ly=None,
           ndim=2, spinful=False, gauge=False, sx=False, currents=False,
           lossL=False, verbose=False):
    r'''
    Write one VMC step to the scalar log (fs) and the observable log (fs2).
    Input:
        k       : step index
        ps      : samples (see ndim, gauge, spinful)
        info    : per-step statistics dict
        fs      : scalar-log file handle
        fs2     : observable-log file handle
        t1      : wall-clock start of this step
        T0, dt  : time origin and step
        Lx, Ly  : lattice size
        ndim    : 2 for (Lx, Ly) samples, 1 for an MPS chain
        spinful : up/down pair per site (X_avg reshaped to [Lx, Ly, 2])
        gauge   : ps is a (matter, gauge) tuple
        sx      : print <sigma^x> instead of the occupation
        currents: also print horizontal/vertical bond currents
        lossL   : append max(info['lossL']) to the scalar line
        verbose : gate the observable print block
    Return:
        None
    '''
    if gauge:
        ps, ns = ps
        ps  = jnp.array(ps).transpose([2, 0, 1])
        Nb  = ps.shape[0]
    elif spinful:
        Nb  = ps[0][0].shape[0]
    elif ndim == 2:
        ps  = jnp.array(ps).transpose([2, 0, 1])
        Nb  = ps.shape[0]
    else:
        Nb  = ps[0].shape[0]

    H_avg   = info['H_avg']
    H_std   = info['H_std']
    H_ste   = H_std/np.sqrt(Nb)

    if spinful:
        X_avg   = info['X_avg'].reshape([Lx, Ly, 2]).real
        su_avg  = X_avg[:, :, 0]
        sd_avg  = X_avg[:, :, 1]
        print('H_avg    :', H_avg, '+/-', H_ste, flush=True)
        print('p_accpt  :', info.get('p_accpt', 1), flush=True)
        if verbose:
            print('su_avg   :\n', show(su_avg))
            print('sd_avg   :\n', show(sd_avg))
        log = su_avg.flatten().tolist() + sd_avg.flatten().tolist()
    elif gauge:
        X_avg   = info['X_avg'].real
        print('H_avg    :', H_avg, '+/-', H_ste, flush=True)
        print('H_std    :', H_std.real, flush=True)
        print('p_accpt  :', info.get('p_accpt', 1), flush=True)
        if verbose:
            print('X_avg   :\n', show(X_avg))
        log = X_avg.flatten().tolist()
    elif currents:
        X_avg   = info['X_avg'].real
        ps_avg  = X_avg[:Lx*Ly].reshape([Lx, Ly])
        Jh_avg  = X_avg[Lx*Ly:Lx*Ly+(Lx-1)*Ly].reshape([Lx-1, Ly])
        Jv_avg  = X_avg[Lx*Ly+(Lx-1)*Ly:].reshape([Lx, Ly-1])
        print('H_avg    :', H_avg, '+/-', H_ste, flush=True)
        print('p_accpt  :', info.get('p_accpt', 1), flush=True)
        if verbose:
            print('ps_avg   :\n', show(ps_avg))
            print('Jh_avg   :\n', show(Jh_avg))
            print('Jv_avg   :\n', show(Jv_avg))
        log = X_avg.real.flatten().tolist()
    elif ndim == 1:
        X_avg   = info['X_avg'].real
        print('H_avg    :', H_avg, '+/-', H_ste, flush=True)
        print('H_std    :', H_std.real, flush=True)
        print('p_accpt  :', info.get('p_accpt', 1), flush=True)
        print('n_avg    : {}\n'.format(np.sum(X_avg)), X_avg)
        log = X_avg.flatten().tolist()
    else:
        X_avg   = info['X_avg'].real
        if sx:
            avg = X_avg[:Lx*Ly].reshape([Lx, Ly])
        else:
            ps_avg  = X_avg[:Lx*Ly].reshape([Lx, Ly])
        print('H_avg    :', H_avg, '+/-', H_ste, flush=True)
        print('H_std    :', H_std.real, flush=True)
        print('p_accpt  :', info.get('p_accpt', 1), flush=True)
        if sx:
            print('sx_avg   : {}\n'.format(np.sum(avg)), show(avg))
        else:
            print('ps_avg   : {}\n'.format(np.sum(ps_avg)), show(ps_avg))
        log = X_avg.real.flatten().tolist()

    output  = [k, T0 + k*abs(dt), H_avg.real, H_ste.real, info.get('p_accpt', 1), info.get('niter', 0), time.time() - t1]
    output  += [info['error_0'], info.get('error', 1), info['|gd|'], info['|X|'], max(info['epsRE'])]
    if lossL:
        output  += [max(info['lossL'])]
    fs.write('\t'.join([str(num) for num in output]) + '\n')
    fs.flush()

    output2 = [k, T0 + k*abs(dt), H_avg.real] + log
    fs2.write('\t'.join([str(num) for num in output2]) + '\n')
    fs2.flush()
