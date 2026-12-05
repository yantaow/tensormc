import sys
import unittest

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np

import tensormc.misc_jax
from tensormc import misc

sys.qr_method = 'chol'
sys.DTYPE = jnp.float64

from tensormc.networks.peps import batch
from tensormc.networks.peps import cmps
from tensormc.networks.peps import tensor
from tensormc.networks.peps.batch import get_x1, get_x2


class PEPSStructuralPlannerTest(unittest.TestCase):

    def test_adaptive_environment_renormalization(self):
        cases = (
            (jnp.float16, jnp.float32, jnp.float32),
            (jnp.bfloat16, jnp.float32, jnp.float32),
            (jnp.float32, jnp.float32, jnp.float32),
            (jnp.float64, jnp.float64, jnp.float64),
            (jnp.complex64, jnp.complex64, jnp.float32),
            (jnp.complex128, jnp.complex128, jnp.float64),
        )
        for dtype, hi, real in cases:
            with self.subTest(dtype=dtype):
                self.assertEqual(tensor._hi_dtype(dtype), hi)
                self.assertEqual(tensor._hi_real(dtype), real)
                data = jnp.asarray([[300, 400], [0, 0]], dtype=dtype)
                if jnp.issubdtype(dtype, jnp.complexfloating):
                    data = data * (1 + 1j)
                normalized, scale = tensor._renorm_E(data)
                self.assertEqual(normalized.dtype, dtype)
                self.assertEqual(scale.dtype, real)
                expected = np.linalg.norm(np.asarray(data, dtype=np.complex128), axis=1)
                np.testing.assert_allclose(scale, np.where(expected > 0, expected, 1),
                                           rtol=1e-6)
                np.testing.assert_allclose(normalized[0], data[0] / expected[0],
                                           rtol=2e-3, atol=2e-3)
                np.testing.assert_array_equal(normalized[1], data[1])

    def test_extreme_single_precision_norms(self):
        for dtype in (jnp.float32, jnp.complex64):
            for value in (1e30, 1e-30):
                with self.subTest(dtype=dtype, value=value):
                    data = jnp.asarray([[value, value], [0, 0]], dtype=dtype)
                    if dtype == jnp.complex64:
                        data = data * (1 + 1j)
                    normalized, scale = tensor._renorm_E(data)
                    expected = np.linalg.norm(np.asarray(data, np.complex128), axis=1)
                    self.assertTrue(np.isfinite(np.asarray(normalized)).all())
                    self.assertTrue(np.isfinite(np.asarray(scale)).all())
                    np.testing.assert_allclose(scale[0], expected[0], rtol=1e-6)
                    np.testing.assert_allclose(normalized[0], data[0] / expected[0], rtol=1e-6)
                    np.testing.assert_array_equal(normalized[1], data[1])

    def test_single_precision_strip_scales_and_batch_axis(self):
        Nb, Ly = 1, 8
        for dtype in (jnp.float32, jnp.complex64, jnp.float64):
            for value in (2., 0.5):
                with self.subTest(dtype=dtype, value=value):
                    peps = [[jnp.asarray([value, 2 * value], dtype=dtype).reshape(2, 1, 1, 1, 1)
                             for _ in range(Ly)]]
                    ps = [[jnp.asarray([y % 2], jnp.int32) for y in range(Ly)]]
                    L = R = cmps.trivial_E(Ly, Nb, dtype)
                    W = cmps.slice_p_col(peps[0], ps[0])
                    _, scales = tensor.SM_env(L, W, R)
                    self.assertTrue(np.isfinite(np.asarray(scales)).all())
                    holes = tensor.get_loghole(L, W, R)
                    for y, hole in enumerate(holes):
                        self.assertEqual(hole.shape, (Nb, 1, 1, 1, 1))
                        np.testing.assert_allclose(hole[0, 0, 0, 0, 0],
                                                   1 / ((1 + y % 2) * value), rtol=3e-4)
                    env = [cmps.trivial_E(Ly, Nb, dtype)]
                    Ks = jnp.ones((1, Ly, 4), dtype)
                    energy, zeros, folded = batch.coupling_hopping_v(
                        Ks, peps, ps, {'LE': env, 'RE': env}, sl_o=True)
                    self.assertEqual(energy.shape, (Nb,))
                    self.assertEqual(zeros.shape, (Nb,))
                    self.assertTrue(np.isfinite(np.asarray(energy)).all())
                    for y in range(Ly):
                        np.testing.assert_allclose(folded[0][y], holes[y].reshape(Nb, -1),
                                                   rtol=2e-5)

    def test_folded_onecol_matches_standalone_holes_and_energy(self):
        Ly = 3
        for Nb in (1, 3):
            for Lx in (1, 2, 5):
                with self.subTest(Nb=Nb, Lx=Lx):
                    peps = [[jnp.asarray([2 + 0.2*x + 0.1*y,
                                          3 + 0.2*x + 0.1*y]).reshape(2, 1, 1, 1, 1)
                             for y in range(Ly)] for x in range(Lx)]
                    ps = [[jnp.asarray([(n + x + y) % 2 for n in range(Nb)])
                           for y in range(Ly)] for x in range(Lx)]
                    env = [cmps.trivial_E(Ly, Nb, jnp.float64) for _ in range(Lx)]
                    Ks = jnp.ones((Lx, Ly, 4), jnp.float64)
                    plain, _ = batch.coupling_hopping_v(Ks, peps, ps, {'LE': env, 'RE': env})
                    folded, zeros, holes = batch.coupling_hopping_v(
                        Ks, peps, ps, {'LE': env, 'RE': env}, sl_o=True)
                    np.testing.assert_allclose(folded, plain, rtol=1e-12, atol=1e-12)
                    np.testing.assert_array_equal(zeros, np.zeros(Nb))
                    self.assertEqual(len(holes), Lx)
                    for x in range(Lx):
                        L = cmps.trivial_E(Ly, Nb, jnp.float64) if x == 0 else env[x-1]
                        R = cmps.trivial_E(Ly, Nb, jnp.float64) if x == Lx-1 else env[x+1]
                        W = cmps.slice_p_col(peps[x], ps[x])
                        expected = tensor.get_loghole(L, W, R)
                        self.assertEqual(len(holes[x]), Ly)
                        for y in range(Ly):
                            self.assertEqual(holes[x][y].shape, (Nb, 1))
                            np.testing.assert_allclose(holes[x][y],
                                                       expected[y].reshape(Nb, -1),
                                                       rtol=1e-12, atol=1e-12)

    def test_saturated_environment_bounds(self):
        def envs(dims):
            return [[jnp.zeros((1, d, 1, d))] for d in dims]
        self.assertEqual(get_x1(envs([1, 2, 4, 4, 4, 2])), 2)
        self.assertEqual(get_x2(envs([2, 4, 4, 4, 2, 1])), 4)
        self.assertEqual(get_x1(envs([1, 2, 4])), 3)
        self.assertEqual(get_x2(envs([4, 2, 1])), 0)
        self.assertEqual(get_x1([]), 0)
        self.assertEqual(get_x2([]), 0)

    def test_bulk_scan_matches_unrolled_columns(self):
        Nb, Ly, D, Dl = 2, 2, 2, 4
        for Lx in (1, 2, 3, 4, 5, 7):
            with self.subTest(Lx=Lx):
                rng = np.random.default_rng(Lx)

                def bond(x, side):
                    edge = x == 0 if side == 'l' else x == Lx-1
                    return 1 if edge else D

                peps = [[jnp.asarray(rng.normal(size=(2, bond(x, 'l'), bond(x, 'r'),
                                                     1 if y == 0 else D, 1 if y == Ly-1 else D)))
                         for y in range(Ly)] for x in range(Lx)]
                ps = [[jnp.asarray(rng.integers(0, 2, Nb)) for y in range(Ly)]
                      for x in range(Lx)]

                def env(chi):
                    return [jnp.asarray(rng.normal(size=(Nb, D, 1 if y == 0 else chi,
                                                         1 if y == Ly-1 else chi)))
                            for y in range(Ly)]

                LE = [env(min(D**(x+1), Dl)) for x in range(Lx)]
                RE = [env(min(D**(Lx-x), Dl)) for x in range(Lx)]
                Ks = jnp.asarray(rng.normal(size=(Lx, Ly, 4)))
                env_ = {'LE': LE, 'RE': RE}

                def run():
                    H_v, _ = batch.coupling_hopping_v.__wrapped__(Ks, peps, ps, {'LE': LE, 'RE': RE})
                    if Lx < 2:
                        return (H_v,)
                    H_d = batch.coupling_hopping_hd.__wrapped__(Ks, peps, ps, env_,
                                                                links=('D+', 'D-'))
                    H_hd = batch.coupling_hopping_hd.__wrapped__(Ks, peps, ps, env_)
                    H_h = batch.coupling_hopping_hd.__wrapped__(Ks, peps, ps, env_,
                                                                links=('H',))
                    return H_v, H_d, H_hd, H_h

                scanned = run()
                original = batch.get_x1
                batch.get_x1 = len
                try:
                    unrolled = run()
                finally:
                    batch.get_x1 = original
                for a, b in zip(scanned, unrolled):
                    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
                if Lx >= 2:
                    _, H_d, H_hd, H_h = scanned
                    np.testing.assert_allclose(H_hd, H_h + H_d, rtol=1e-10, atol=1e-10)

    def test_get_x1_d_one_terminates(self):
        self.assertEqual(misc.get_x1(1, 1), 0)
        with self.assertRaises(ValueError):
            misc.get_x1(1, 2)

    def test_mc_sweep_bulk_scan_matches_unrolled_columns(self):
        Nb, Ly, D, Dl = 3, 3, 2, 4
        for Lx in (2, 4, 6):
            with self.subTest(Lx=Lx):
                rng = np.random.default_rng(Lx)

                def bond(edge):
                    return 1 if edge else D

                peps = [[jnp.asarray(rng.normal(size=(2, bond(x == 0), bond(x == Lx-1),
                                                     bond(y == 0), bond(y == Ly-1))))
                         for y in range(Ly)] for x in range(Lx)]
                ps = [[jnp.asarray(rng.integers(0, 2, Nb)) for y in range(Ly)]
                      for x in range(Lx)]
                keys = jax.random.split(jax.random.PRNGKey(Lx), Nb)
                keys, RE, *_ = batch.SL_env.__wrapped__(keys, peps, ps, Dl, side='R') \
                    if Lx > 3 else (keys, [cmps.trivial_E(Ly, Nb, jnp.float64)] * Lx)

                def run():
                    onecol = batch.MC_sweep_onecol.__wrapped__(keys, peps,
                                                               [list(c) for c in ps], Dl, RE, 2)
                    twocol = batch.MC_sweep_twocol.__wrapped__(keys, peps,
                                                               [list(c) for c in ps], Dl, RE, 2)
                    return onecol, twocol

                scanned = run()
                original = batch.misc.get_x1
                batch.misc.get_x1 = lambda D, Dp: Lx
                try:
                    unrolled = run()
                finally:
                    batch.misc.get_x1 = original
                for a, b in zip(jax.tree.leaves(scanned), jax.tree.leaves(unrolled)):
                    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
