import copy
import sys
import unittest

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np

import tensormc.misc_jax

sys.DTYPE = jnp.float64
sys.M = -1
sys.N = 3
sys.Qs = np.zeros((2, 3), dtype=np.int32)
sys.qr_method = 'chol'

from tensormc.networks.gpeps import batch
from tensormc.networks.gpeps import utils
from tensormc.networks.peps import cmps
from tensormc.networks.peps import tensor


class GPEPSEnvironmentScaleTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        np.random.seed(11)
        cls.N = 3
        cls.Nb = 3
        cls.Ly = 3
        cls.peps = utils.random_peps(2, cls.Ly, cls.N, 2)
        cls.ps, cls.ns = utils.get_ps(cls.N, -1, 2, cls.Ly, cls.Nb, False)
        cls.L = cmps.trivial_E(cls.Ly, cls.Nb, jnp.float64)
        cls.R = cmps.trivial_E(cls.Ly, cls.Nb, jnp.float64)
        cls.W0 = batch.slice_p_col(0, cls.peps, cls.ps, cls.ns)
        cls.W1 = batch.slice_p_col(1, cls.peps, cls.ps, cls.ns)

    def unnormalized_env(self, side):
        env = [None] * self.Ly
        E = tensor.trivial_E(self.Nb, 4, jnp.float64)
        ys = range(self.Ly) if side == 'B' else range(self.Ly - 1, -1, -1)
        transfer = tensor.BT4 if side == 'B' else tensor.TT4
        for y in ys:
            E = transfer(E, self.L[y], self.W0[y], self.W1[y], self.R[y])
            env[y] = E
        return env

    def test_normalized_local_ratios_match_unnormalized_z3(self):
        BE, nrm_B = tensor.DM_env(self.L, self.W0, self.W1, self.R, side='B')
        TE, nrm_T = tensor.DM_env(self.L, self.W0, self.W1, self.R, side='T')
        BE0 = self.unnormalized_env('B')
        TE0 = self.unnormalized_env('T')
        full = jnp.squeeze(BE0[-1])
        unit_full = jnp.squeeze(BE[-1])
        np.testing.assert_allclose(unit_full * nrm_B[-1], full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jnp.squeeze(TE[0]) * nrm_T[0], full,
                                   rtol=1e-12, atol=1e-12)

        for y in range(self.Ly - 1):
            with self.subTest(y=y):
                B = tensor.trivial_E(self.Nb, 4, jnp.float64) if y == 0 else BE[y - 1]
                T = tensor.trivial_E(self.Nb, 4, jnp.float64) if y == self.Ly - 2 else TE[y + 2]
                B0 = tensor.trivial_E(self.Nb, 4, jnp.float64) if y == 0 else BE0[y - 1]
                T0 = tensor.trivial_E(self.Nb, 4, jnp.float64) if y == self.Ly - 2 else TE0[y + 2]
                sB = jnp.ones(self.Nb) if y == 0 else nrm_B[y - 1]
                sT = jnp.ones(self.Nb) if y == self.Ly - 2 else nrm_T[y + 2]
                term = batch.mark_site('UUUU', -1 if y == 0 else 1)
                common = {'N': self.N, 'x': 0, 'y': y, 'L': self.L, 'R': self.R}
                amp, _, _ = batch.foursite_action(
                    self.peps, copy.deepcopy(self.ps), copy.deepcopy(self.ns), term,
                    dict(common, B=B, T=T))
                amp0, _, _ = batch.foursite_action(
                    self.peps, copy.deepcopy(self.ps), copy.deepcopy(self.ns), term,
                    dict(common, B=B0, T=T0))
                corrected = amp / unit_full * (sB * sT / nrm_B[-1])
                np.testing.assert_allclose(amp * sB * sT, amp0, rtol=2e-12, atol=2e-12)
                np.testing.assert_allclose(corrected, amp0 / full, rtol=2e-12, atol=2e-12)

    def test_normalized_acceptance_ratio_matches_unnormalized_z3(self):
        BE, nrm_B = tensor.DM_env(self.L, self.W0, self.W1, self.R, side='B')
        TE, nrm_T = tensor.DM_env(self.L, self.W0, self.W1, self.R, side='T')
        BE0 = self.unnormalized_env('B')
        TE0 = self.unnormalized_env('T')
        P_old = jnp.abs(jnp.squeeze(TE[0])) ** 2
        nrm_old = nrm_T[0]
        full = jnp.squeeze(TE0[0])
        term = jnp.broadcast_to(batch.mark_site('UUUU', 1), (self.Nb, 8))

        for y in range(self.Ly - 1):
            with self.subTest(y=y):
                B = tensor.trivial_E(self.Nb, 4, jnp.float64) if y == 0 else BE[y - 1]
                T = tensor.trivial_E(self.Nb, 4, jnp.float64) if y == self.Ly - 2 else TE[y + 2]
                B0 = tensor.trivial_E(self.Nb, 4, jnp.float64) if y == 0 else BE0[y - 1]
                T0 = tensor.trivial_E(self.Nb, 4, jnp.float64) if y == self.Ly - 2 else TE0[y + 2]
                sB = jnp.ones(self.Nb) if y == 0 else nrm_B[y - 1]
                sT = jnp.ones(self.Nb) if y == self.Ly - 2 else nrm_T[y + 2]
                common = {'N': self.N, 'x': 0, 'y': y, 'L': self.L, 'R': self.R}
                amp, _, _ = batch.foursite_action(
                    self.peps, copy.deepcopy(self.ps), copy.deepcopy(self.ns), term,
                    dict(common, B=B, T=T))
                amp0, _, _ = batch.foursite_action(
                    self.peps, copy.deepcopy(self.ps), copy.deepcopy(self.ns), term,
                    dict(common, B=B0, T=T0))
                normalized_ratio = (jnp.abs(amp) ** 2 / P_old) * (sB * sT / nrm_old) ** 2
                explicit_ratio = jnp.abs(amp0 / full) ** 2
                np.testing.assert_allclose(normalized_ratio, explicit_ratio,
                                           rtol=2e-12, atol=2e-12)


if __name__ == '__main__':
    unittest.main()
