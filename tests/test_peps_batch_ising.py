import sys
import unittest
from unittest import mock

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np

import tensormc.misc_jax

sys.DTYPE = jnp.complex128
sys.qr_method = 'chol'

from tensormc.networks.peps import batch_ising
from tensormc.networks.peps import cmps
from tensormc.networks.peps import tensor


class PEPSBatchIsingTest(unittest.TestCase):

    def make_inputs(self, Lx, Ly=2, Nb=3):
        peps = []
        for x in range(Lx):
            column = []
            for y in range(Ly):
                values = np.arange(2, dtype=np.float64).reshape(2, 1, 1, 1, 1)
                values = values + 2 + x + 0.25 * y
                column.append(jnp.asarray(values, dtype=jnp.complex128))
            peps.append(column)
        ps = [[jnp.asarray((np.arange(Nb) + x + y) % 2, dtype=jnp.int32)
               for y in range(Ly)] for x in range(Lx)]
        envs = [cmps.trivial_E(Ly, Nb, jnp.complex128) for _ in range(Lx)]
        return peps, ps, {'LE': envs, 'RE': envs}

    def direct_coupling(self, peps, ps, env, O):
        Lx, Ly, Nb = len(peps), len(peps[0]), len(ps[0][0])
        result = []
        for x in range(Lx):
            L = cmps.trivial_E(Ly, Nb, peps[0][0].dtype) if x == 0 else env['LE'][x - 1]
            R = cmps.trivial_E(Ly, Nb, peps[0][0].dtype) if x == Lx - 1 else env['RE'][x + 1]
            W = cmps.slice_p_col(peps[x], ps[x])
            BE, nrm_B = tensor.SM_env(L, W, R, side='B')
            TE, nrm_T = tensor.SM_env(L, W, R, side='T')
            N_loc = BE[-1][:, 0, 0, 0]
            ones = jnp.ones(Nb, jnp.float64)
            column = []
            for y in range(Ly):
                B = tensor.trivial_E(Nb, 3, peps[0][0].dtype) if y == 0 else BE[y - 1]
                sB = ones if y == 0 else nrm_B[y - 1]
                T = tensor.trivial_E(Nb, 3, peps[0][0].dtype) if y == Ly - 1 else TE[y + 1]
                sT = ones if y == Ly - 1 else nrm_T[y + 1]
                if O is None:
                    inserted = tensor.slice_p(peps[x][y], (ps[x][y] + 1) % 2)
                else:
                    inserted = jnp.tensordot(jnp.take(O, ps[x][y], axis=0),
                                             peps[x][y], [[1], [0]])
                B = tensor.BT3(B, L[y], inserted, R[y])
                local = jnp.einsum('iabc,iabc->i', B, T)
                column.append(local / N_loc * (sB * sT / nrm_B[-1]))
            result.append(column)
        return result

    def test_coupling_matches_direct_traversal_for_short_lattices(self):
        sigma_y = jnp.asarray([[0, -1j], [1j, 0]], dtype=jnp.complex128)
        for Lx in (1, 3, 5):
            peps, ps, env = self.make_inputs(Lx)
            for operator in (None, sigma_y):
                with self.subTest(Lx=Lx, operator=operator is not None):
                    actual = np.asarray(batch_ising.coupling_onesite(peps, ps, env, operator))
                    expected = np.asarray(self.direct_coupling(peps, ps, env, operator))
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_coupling_bulk_scan_matches_direct_traversal(self):
        Nb, Ly, D, Dl = 3, 3, 2, 4
        sigma_y = jnp.asarray([[0, -1j], [1j, 0]], dtype=jnp.complex128)
        for Lx in (2, 4, 7):
            rng = np.random.default_rng(Lx)

            def bond(edge):
                return 1 if edge else D

            def rand(*shape):
                return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

            peps = [[rand(2, bond(x == 0), bond(x == Lx-1), bond(y == 0), bond(y == Ly-1))
                     for y in range(Ly)] for x in range(Lx)]
            ps = [[jnp.asarray(rng.integers(0, 2, Nb)) for y in range(Ly)] for x in range(Lx)]

            def env(chi):
                return [rand(Nb, D, 1 if y == 0 else chi, 1 if y == Ly-1 else chi)
                        for y in range(Ly)]

            LE = [env(min(D**(x+1), Dl)) for x in range(Lx)]
            RE = [env(min(D**(Lx-x), Dl)) for x in range(Lx)]
            for operator in (None, sigma_y):
                with self.subTest(Lx=Lx, operator=operator is not None):
                    actual = batch_ising.coupling_onesite(peps, ps, {'LE': LE, 'RE': RE},
                                                          operator)
                    expected = self.direct_coupling(peps, ps, {'LE': LE, 'RE': RE}, operator)
                    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected),
                                               rtol=1e-10, atol=1e-12)

    def test_mc_sweep_bulk_scan_matches_unrolled_columns(self):
        Nb, Ly, D, Dl = 3, 3, 2, 4
        for Lx in (2, 4, 6):
            with self.subTest(Lx=Lx):
                rng = np.random.default_rng(Lx)

                def bond(edge):
                    return 1 if edge else D

                def rand(*shape):
                    return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

                peps = [[rand(2, bond(x == 0), bond(x == Lx-1), bond(y == 0), bond(y == Ly-1))
                         for y in range(Ly)] for x in range(Lx)]
                ps = [[jnp.asarray(rng.integers(0, 2, Nb)) for y in range(Ly)]
                      for x in range(Lx)]
                RE = [None] + [[rand(Nb, D, 1 if y == 0 else min(D**(Lx-x), Dl),
                                     1 if y == Ly-1 else min(D**(Lx-x), Dl))
                                for y in range(Ly)] for x in range(1, Lx)]
                keys = jax.random.split(jax.random.PRNGKey(Lx), Nb)

                def run():
                    return batch_ising.MC_sweep_onecol.__wrapped__(
                            keys, peps, [list(c) for c in ps], Dl, RE, 2)

                scanned = run()
                with mock.patch.object(batch_ising.misc, 'get_x1', lambda D, Dp: Lx):
                    unrolled = run()
                for a, b in zip(jax.tree.leaves(scanned), jax.tree.leaves(unrolled)):
                    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)

    def test_mc_sweep_preserves_column_order_keys_and_statistics(self):
        Lx, Ly, Nb = 5, 1, 2
        peps, ps, _ = self.make_inputs(Lx, Ly, Nb)
        RE = [cmps.trivial_E(Ly, Nb, jnp.complex128) for _ in range(Lx)]
        keys = jnp.arange(Nb, dtype=jnp.uint32)[:, None].repeat(2, axis=1)

        def fake_attempt(keys, mps, ps_col, L, R, Dl, biter):
            marker = jnp.real(mps[0][0, 0, 0, 0, 0]).astype(jnp.int32)
            ps_col = [value + marker for value in ps_col]
            L = [value + marker for value in L]
            nrm = jnp.full((Nb,), marker, dtype=jnp.float64)
            eps = marker.astype(jnp.float64)
            stats = jnp.asarray([Nb, marker % 2], dtype=jnp.int32)
            return keys + marker.astype(jnp.uint32), ps_col, L, nrm, eps, stats

        expected_markers = np.asarray([2 + x for x in range(Lx)])
        with mock.patch.object(batch_ising, 'attempt_onecol', fake_attempt):
            actual_keys, env, actual_ps = batch_ising.MC_sweep_onecol.__wrapped__(
                    keys, peps, ps, 1, RE, 2)
        np.testing.assert_array_equal(actual_keys, keys + expected_markers.sum())
        for x, marker in enumerate(expected_markers):
            np.testing.assert_array_equal(actual_ps[x][0], ps[x][0] + marker)
            np.testing.assert_array_equal(
                    env['LE'][x][0],
                    jnp.ones_like(env['LE'][x][0]) + expected_markers[:x + 1].sum())
        expected_acceptance = np.sum(expected_markers % 2) / (Lx * Nb)
        np.testing.assert_allclose(env['p_accpt'], expected_acceptance)


if __name__ == '__main__':
    unittest.main()
