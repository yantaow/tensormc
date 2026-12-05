import sys
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

import tensormc.misc_jax

jax.config.update('jax_enable_x64', True)
sys.qr_method = 'chol'

from tensormc.networks.fpeps import batch
from tensormc.networks.fpeps import compress
from tensormc.networks.fpeps import cmps
from tensormc.networks.fpeps import tensor
from tensormc.networks.fpeps import tensor_unbatch


class FPEPSHybridTest(unittest.TestCase):

    def test_adaptive_sparse_environment_renormalization(self):
        cases = (
            (jnp.float16, jnp.float32, jnp.float32),
            (jnp.bfloat16, jnp.float32, jnp.float32),
            (jnp.float32, jnp.float32, jnp.float32),
            (jnp.float64, jnp.float64, jnp.float64),
            (jnp.complex64, jnp.complex64, jnp.float32),
            (jnp.complex128, jnp.complex128, jnp.float64),
        )
        for module in (tensor, tensor_unbatch):
            for dtype, hi, real in cases:
                with self.subTest(module=module.__name__, dtype=dtype):
                    self.assertEqual(module._hi_dtype(dtype), hi)
                    self.assertEqual(module._hi_real(dtype), real)
                    data = jnp.asarray([[300, 400], [0, 0]], dtype=dtype)
                    if jnp.issubdtype(dtype, jnp.complexfloating):
                        data = data * (1 + 1j)
                    if module is tensor_unbatch:
                        charge = jnp.asarray(1)
                        data = data[0]
                    else:
                        charge = jnp.asarray([0, 1])
                    (actual_charge, normalized), scale = module._renorm_E((charge, data))
                    np.testing.assert_array_equal(actual_charge, charge)
                    self.assertEqual(normalized.dtype, dtype)
                    self.assertEqual(scale.dtype, real)
                    expected = np.linalg.norm(np.asarray(data, dtype=np.complex128), axis=-1)
                    np.testing.assert_allclose(scale, np.where(expected > 0, expected, 1),
                                               rtol=1e-6)
                    np.testing.assert_allclose(normalized, data / np.expand_dims(
                        np.where(expected > 0, expected, 1), axis=-1),
                        rtol=2e-3, atol=2e-3)

    def test_sparse_norm_extremes_and_running_scales(self):
        for module in (tensor, tensor_unbatch):
            for dtype in (jnp.float32, jnp.complex64):
                for magnitude in (1e30, 1e-30):
                    with self.subTest(module=module.__name__, dtype=dtype, magnitude=magnitude):
                        values = jnp.asarray([magnitude, magnitude * 0.5], dtype=dtype)
                        if dtype == jnp.complex64:
                            values = values * (1 + 1j)
                        data = values if module is tensor_unbatch else values[None, :]
                        charge = jnp.asarray(0) if module is tensor_unbatch else jnp.asarray([0])
                        (q, normalized), scale = module._renorm_E((charge, data))
                        expected = np.linalg.norm(np.asarray(values, dtype=np.complex128))
                        np.testing.assert_allclose(scale, expected, rtol=1e-6)
                        np.testing.assert_allclose(np.linalg.norm(normalized), 1, rtol=1e-6)
                        np.testing.assert_array_equal(q, charge)
                        self.assertEqual(scale.dtype, jnp.float32)
        for module in (tensor, tensor_unbatch):
            for magnitude in (2., 0.5):
                value = jnp.asarray(magnitude, jnp.complex64)
                charge = jnp.asarray(0, jnp.int32)
                from tensormc.networks.fpeps import sparse
                column = []
                for legs in (2, 3, 3, 2):
                    fat = jnp.full((2,) * legs, value, jnp.complex64)
                    q, data = sparse.slice_fat((charge, fat), 0, 'split')
                    if module is tensor:
                        q, data = q.reshape((1,)), data[None, ...]
                    column.append((q, data))
                env, scales = module.ZM_env(column, column)
                self.assertTrue(np.isfinite(np.asarray(env[-1][1])).all())
                self.assertGreater(float(np.asarray(scales[-1]).flat[0]), 0)
                self.assertTrue(np.isfinite(np.asarray(scales[-1])).all())
                self.assertEqual(scales[-1].dtype, jnp.float32)

    def test_spinful_reduced_slice_preserves_batch(self):
        from tensormc.networks.fpeps import sparse
        for Nb in (1, 2):
            for physical in (0, 1, 2, 3):
                with self.subTest(Nb=Nb, physical=physical):
                    fat = jnp.arange(4 * 2 * 2, dtype=jnp.float64).reshape(4, 2, 2, 1, 1)
                    fat = fat.astype(jnp.complex128)
                    samples = jnp.full((Nb,), physical, jnp.int32)
                    actual = tensor.slice_p((0, fat), samples)
                    expected = jax.vmap(lambda s: sparse.slice_fat(
                        ((s % 2), fat[s].reshape(2, 2)), 0, 'split'))(samples)
                    self.assertEqual(actual[1].shape[0], Nb)
                    np.testing.assert_allclose(actual[1], expected[1])

    def test_spinful_real_sparse_vertical_hop(self):
        peps = [[(0, jnp.ones((4, 1 if x == 0 else 2, 1 if x == 1 else 2,
                               1 if y == 0 else 2, 1 if y == 1 else 2), jnp.complex128))
                 for y in range(2)] for x in range(2)]
        samples = [[jnp.asarray([3, 0], jnp.int32),
                    jnp.asarray([0, 0], jnp.int32)] for _ in range(2)]
        right = cmps.slice_p_col(peps[1], samples[1])
        data = {'y': 0, 'L': None, 'R': right, 'B': None, 'T': None}
        for spin in (0, 1):
            for fermion in (False, True):
                with self.subTest(spin=spin, fermion=fermion):
                    mark = batch.mark_site('V', spin)
                    full = batch.twosite_action_v(peps[0], samples[0], mark, data,
                                                  fermion=fermion)[0]
                    self.assertEqual(full.shape, (2,))
                    self.assertTrue(np.isfinite(np.asarray(full)).all())

    def test_folded_onecol_matches_standalone_holes_and_energy(self):
        Nb, Ly = 3, 2
        for Lx in (1, 2, 5):
            with self.subTest(Lx=Lx):
                peps = [[(0, jnp.ones((2, 1, 1, 1, 1), jnp.complex128))
                         for y in range(Ly)] for x in range(Lx)]
                ps = [[jnp.asarray([(n + x + y) % 2 for n in range(Nb)])
                       for y in range(Ly)] for x in range(Lx)]
                Ks = jnp.ones((Lx, Ly, 2), jnp.complex128)
                env = [[(jnp.zeros((Nb,), jnp.int32),
                         jnp.ones((Nb, 1, 1), jnp.complex128))
                        for _ in range(Ly)] for _ in range(Lx)]
                def fake_slice(column, samples):
                    return [(s, jnp.ones((Nb, 1, 1, 1, 1, 1, 1, 1, 1),
                                         jnp.complex128)) for s in samples]

                def fake_env(left, W, right, side='B', fermion=False):
                    values = [(jnp.zeros((Nb,), jnp.int32),
                               jnp.ones((Nb,), jnp.complex128)) for _ in W]
                    scales = [jnp.ones((Nb,), jnp.float64) for _ in W]
                    return values, scales

                def fake_hole(left, right, bottom, top, w, amplitude,
                              sB, sT, full, fermion=False, y=0):
                    return w[0], (w[0] + 1).astype(jnp.complex128)[:, None]

                def fake_action(mps, samples, mark, data, fermion=False):
                    return (samples[data['y']] != samples[data['y']+1]).astype(
                        jnp.complex128), None, None

                def fake_renorm(E):
                    return E, jnp.ones((Nb,), jnp.float64)

                def fake_BT3(B, L, W, R, fermion=False):
                    return W

                patches = (mock.patch.object(cmps, 'slice_p_col', fake_slice),
                           mock.patch.object(tensor, 'SM_env', fake_env),
                           mock.patch.object(tensor, 'hole_row', fake_hole),
                           mock.patch.object(tensor, 'BT3', fake_BT3),
                           mock.patch.object(tensor, '_renorm_E', fake_renorm),
                           mock.patch.object(batch, 'twosite_action_v', fake_action))
                with patches[0], patches[1], patches[2], patches[3], patches[4], \
                        patches[5]:
                    plain, _ = batch.coupling_hopping_v(
                        Ks, peps, ps, {'LE': env, 'RE': env}, False, False)
                    folded, zeros, holes = batch.coupling_hopping_v(
                        Ks, peps, ps, {'LE': env, 'RE': env}, False, False, sl_o=True)
                    np.testing.assert_allclose(folded, plain, rtol=1e-12, atol=1e-12)
                    np.testing.assert_array_equal(zeros, np.zeros(Nb))
                    self.assertEqual(len(holes), Lx)
                    for x in range(Lx):
                        W = cmps.slice_p_col(peps[x], ps[x])
                        L = None if x == 0 else env[x-1]
                        R = None if x == Lx-1 else env[x+1]
                        expected = tensor.get_loghole(L, W, R, fermion=False)
                        self.assertEqual(len(holes[x]), Ly)
                        for y in range(Ly):
                            self.assertEqual(holes[x][y].shape, (Nb, 1))
                            np.testing.assert_allclose(holes[x][y],
                                                       expected[y][1].reshape(Nb, -1),
                                                       rtol=1e-12, atol=1e-12)

    def test_vertical_hopping_scan_matches_unrolled_and_standalone_holes(self):
        import tensormc.networks.peps.utils as util
        Nb, D, Dl = 3, 2, 4
        for Lx, Ly, spinful in ((2, 3, 0), (6, 3, 0), (5, 3, 1)):
            with self.subTest(Lx=Lx, Ly=Ly, spinful=spinful):
                nd = 4 if spinful else 2
                rng = np.random.default_rng(Lx * 10 + Ly)
                np.random.seed(Lx * 10 + Ly)
                x_, y_ = Lx // 2, Ly // 2
                raw = util.random_peps(Lx, Ly, D, jnp.complex128, d=nd, dist='uniformP')
                peps = [[(int(x == x_ and y == y_), raw[x][y]) for y in range(Ly)]
                        for x in range(Lx)]
                ps = []
                for n in range(Nb):
                    if spinful:
                        cfg = rng.integers(0, nd, Lx * Ly)
                        cfg[0] ^= 1 - np.sum(cfg % 2) % 2
                    else:
                        M = (Lx * Ly) // 2
                        M = M if M % 2 else M + 1
                        cfg = np.zeros(Lx * Ly, int)
                        cfg[rng.choice(Lx * Ly, M, replace=False)] = 1
                    ps.append(cfg.reshape(Lx, Ly))
                ps = np.array(ps).transpose([1, 2, 0])
                ps = [[jnp.asarray(ps[x, y]) for y in range(Ly)] for x in range(Lx)]
                keys = jax.random.split(jax.random.PRNGKey(Lx), Nb)
                keys, LE, *_ = batch.SL_env(keys, peps, ps, Dl, biter=2, side='L',
                                            fermion=True, x_=x_, y_=y_)
                keys, RE, *_ = batch.SL_env(keys, peps, ps, Dl, biter=2, side='R',
                                            fermion=True, x_=x_, y_=y_)
                Ks = jnp.asarray(rng.normal(size=(Lx, Ly, 2)) + 1j * rng.normal(size=(Lx, Ly, 2)))
                if spinful:
                    Ks = jnp.stack([Ks, 0.7 * Ks.conj()])

                def run():
                    H, _ = batch.coupling_hopping_v.__wrapped__(
                        Ks, peps, ps, {'LE': LE, 'RE': RE}, True, True)
                    Hf, zeros, holes = batch.coupling_hopping_v.__wrapped__(
                        Ks, peps, ps, {'LE': LE, 'RE': RE}, True, True, sl_o=True)
                    return H, Hf, holes

                scanned = run()
                with mock.patch.object(batch, 'get_x1', len):
                    unrolled = run()
                for a, b in zip(jax.tree.leaves(scanned), jax.tree.leaves(unrolled)):
                    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
                H, Hf, holes = scanned
                np.testing.assert_allclose(Hf, H, rtol=1e-10, atol=1e-12)
                for x in range(Lx):
                    W = cmps.slice_p_col(peps[x], ps[x])
                    L = None if x == 0 else LE[x-1]
                    R = None if x == Lx-1 else RE[x+1]
                    expected = tensor.get_loghole(L, W, R, fermion=True)
                    for y in range(Ly):
                        np.testing.assert_allclose(holes[x][y],
                                                   expected[y][1].reshape(Nb, -1),
                                                   rtol=1e-10, atol=1e-12)

    def test_twocol_hopping_links_and_scan(self):
        import tensormc.networks.peps.utils as util
        Nb, D, Dl = 3, 2, 4
        for Lx, Ly, spinful in ((2, 3, 0), (6, 3, 0), (5, 3, 1)):
            with self.subTest(Lx=Lx, Ly=Ly, spinful=spinful):
                nd = 4 if spinful else 2
                rng = np.random.default_rng(Lx * 10 + Ly)
                np.random.seed(Lx * 10 + Ly)
                x_, y_ = Lx // 2, Ly // 2
                raw = util.random_peps(Lx, Ly, D, jnp.complex128, d=nd, dist='uniformP')
                peps = [[(int(x == x_ and y == y_), raw[x][y]) for y in range(Ly)]
                        for x in range(Lx)]
                ps = []
                for n in range(Nb):
                    if spinful:
                        cfg = rng.integers(0, nd, Lx * Ly)
                        cfg[0] ^= 1 - np.sum(cfg % 2) % 2
                    else:
                        M = (Lx * Ly) // 2
                        M = M if M % 2 else M + 1
                        cfg = np.zeros(Lx * Ly, int)
                        cfg[rng.choice(Lx * Ly, M, replace=False)] = 1
                    ps.append(cfg.reshape(Lx, Ly))
                ps = np.array(ps).transpose([1, 2, 0])
                ps = [[jnp.asarray(ps[x, y]) for y in range(Ly)] for x in range(Lx)]
                keys = jax.random.split(jax.random.PRNGKey(Lx), Nb)
                keys, LE, *_ = batch.SL_env(keys, peps, ps, Dl, biter=2, side='L',
                                            fermion=True, x_=x_, y_=y_)
                keys, RE, *_ = batch.SL_env(keys, peps, ps, Dl, biter=2, side='R',
                                            fermion=True, x_=x_, y_=y_)
                env = {'LE': LE, 'RE': RE}
                Ks = jnp.asarray(rng.normal(size=(Lx, Ly, 4)) + 1j * rng.normal(size=(Lx, Ly, 4)))
                if spinful:
                    Ks = jnp.stack([Ks, 0.6 * Ks.conj()])

                def run():
                    return [batch.coupling_hopping_hd.__wrapped__(
                                Ks, peps, ps, env, True, True, links=links)
                            for links in (('H',), ('D+', 'D-'), ('H', 'D+', 'D-'))]

                scanned = run()
                with mock.patch.object(batch, 'get_x1', len):
                    unrolled = run()
                for a, b in zip(scanned, unrolled):
                    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
                H_h, H_d, H_hd = scanned
                np.testing.assert_allclose(H_hd, H_h + H_d, rtol=1e-10, atol=1e-12)

    def test_sl_env_scan_matches_unrolled_columns(self):
        import tensormc.networks.peps.utils as util
        Nb, D, Dl = 3, 2, 4
        for Lx, Ly, spinful in ((4, 3, 0), (7, 3, 0), (6, 3, 1)):
            with self.subTest(Lx=Lx, Ly=Ly, spinful=spinful):
                sys.M = 1
                nd = 4 if spinful else 2
                rng = np.random.default_rng(Lx * 10 + Ly)
                np.random.seed(Lx * 10 + Ly)
                x_, y_ = Lx // 2, Ly // 2
                raw = util.random_peps(Lx, Ly, D, jnp.complex128, d=nd, dist='uniformP')
                peps = [[(int(x == x_ and y == y_), raw[x][y]) for y in range(Ly)]
                        for x in range(Lx)]
                ps = [[jnp.asarray(rng.integers(0, nd, Nb)) for y in range(Ly)]
                      for x in range(Lx)]
                keys = jax.random.split(jax.random.PRNGKey(Lx), Nb)

                def run():
                    return [batch.SL_env.__wrapped__(keys, peps, ps, Dl, biter=2, side=side,
                                                     fermion=True, x_=x_, y_=y_)
                            for side in ('L', 'R', 'T')]

                scanned = run()
                with mock.patch.object(batch.misc, 'get_x1', lambda D, Dp: max(Lx, Ly)):
                    unrolled = run()
                for a, b in zip(scanned, unrolled):
                    self.assertEqual(jax.tree.structure(a), jax.tree.structure(b))
                    for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                        np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-12)
                for _, env, nrms, epss, info in scanned[:2]:
                    self.assertEqual(len(env), Lx)
                    self.assertEqual(len(nrms), Lx)

    def test_compression_row_scan_matches_unrolled_rows(self):
        import tensormc.networks.peps.utils as util
        Nb, Lx, D = 3, 4, 2
        for Ly, spinful, Dl in ((6, 0, 4), (8, 0, 8), (6, 1, 4)):
            with self.subTest(Ly=Ly, spinful=spinful, Dl=Dl):
                sys.M = 1
                nd = 4 if spinful else 2
                rng = np.random.default_rng(Ly)
                np.random.seed(Ly)
                x_, y_ = Lx // 2, Ly // 2
                raw = util.random_peps(Lx, Ly, D, jnp.complex128, d=nd, dist='uniformP')
                peps = [[(int(x == x_ and y == y_), raw[x][y]) for y in range(Ly)]
                        for x in range(Lx)]
                ps = [[jnp.asarray(rng.integers(0, nd, Nb)) for y in range(Ly)]
                      for x in range(Lx)]
                keys = jax.random.split(jax.random.PRNGKey(Ly), Nb)

                def run():
                    return [batch.SL_env.__wrapped__(keys, peps, ps, Dl, biter=2, side=side,
                                                     fermion=True, x_=x_, y_=y_)
                            for side in ('L', 'R')]

                scanned = run()
                with mock.patch.object(compress, 'get_x1', len):
                    unrolled = run()
                for a, b in zip(scanned, unrolled):
                    self.assertEqual(jax.tree.structure(a), jax.tree.structure(b))
                    for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                        np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-12)

    def test_mc_sweeps_scan_matches_unrolled_columns(self):
        import tensormc.networks.peps.utils as util
        Nb, D, Dl = 3, 2, 4
        for Lx, Ly, spinful in ((2, 3, 0), (6, 3, 0), (5, 3, 1)):
            with self.subTest(Lx=Lx, Ly=Ly, spinful=spinful):
                nd = 4 if spinful else 2
                rng = np.random.default_rng(Lx * 10 + Ly)
                np.random.seed(Lx * 10 + Ly)
                x_, y_ = Lx // 2, Ly // 2
                raw = util.random_peps(Lx, Ly, D, jnp.complex128, d=nd, dist='uniformP')
                peps = [[(int(x == x_ and y == y_), raw[x][y]) for y in range(Ly)]
                        for x in range(Lx)]
                ps = []
                for n in range(Nb):
                    if spinful:
                        cfg = rng.integers(0, nd, Lx * Ly)
                        cfg[0] ^= 1 - np.sum(cfg % 2) % 2
                    else:
                        M = (Lx * Ly) // 2
                        M = M if M % 2 else M + 1
                        cfg = np.zeros(Lx * Ly, int)
                        cfg[rng.choice(Lx * Ly, M, replace=False)] = 1
                    ps.append(cfg.reshape(Lx, Ly))
                ps = np.array(ps).transpose([1, 2, 0])
                ps = [[jnp.asarray(ps[x, y]) for y in range(Ly)] for x in range(Lx)]
                keys = jax.random.split(jax.random.PRNGKey(Lx), Nb)
                keys, RE, *_ = batch.SL_env(keys, peps, ps, Dl, biter=2, side='R',
                                            fermion=True, x_=x_, y_=y_)

                def run():
                    onecol = batch.MC_sweep_onecol.__wrapped__(
                        keys, peps, [list(c) for c in ps], Dl, RE, 2, fermion=True)
                    twocol = batch.MC_sweep_twocol.__wrapped__(
                        keys, peps, [list(c) for c in ps], Dl, RE, 2, fermion=True)
                    return onecol, twocol

                scanned = run()
                with mock.patch.object(batch.misc, 'get_x1', lambda D, Dp: Lx):
                    unrolled = run()
                for a, b in zip(jax.tree.leaves(scanned), jax.tree.leaves(unrolled)):
                    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
                for _, env, new_ps in scanned:
                    self.assertEqual(len(env['LE']), Lx)
                    self.assertEqual(len(new_ps), Lx)

    def test_to_form_single_site(self):
        psi = [(0, jnp.array([3.0, 4.0]))]
        result, norm = compress.to_form(psi)
        self.assertIs(result, psi)
        self.assertEqual(float(norm), 5.0)


if __name__ == '__main__':
    unittest.main()
