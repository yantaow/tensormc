import sys
import unittest

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np

sys.DTYPE = jnp.float64
sys.N = 3
sys.Qs = np.zeros((4, 4), dtype=np.int32)
sys.qr_method = 'chol'

from tensormc.networks.gpeps import gauge_redundancy as gr
from tensormc.networks.gpeps import utils


class GPEPSGaugeRedundancyTest(unittest.TestCase):

    def test_z3_d2_open_boundary_preconditioner(self):
        np.random.seed(7)
        peps = utils.random_peps(4, 4, 3, 2)
        charges = [[np.asarray(q) for q, _ in col] for col in peps]
        nparams = sum(T.size for col in peps for _, T in col)
        nbond_gauges = (4 * 3 + 4 * 3) * 3 * 2**2
        gauge_rank = nbond_gauges - 3 * 3

        bare = gr.gauge_vectors_bare(peps, N=3)
        self.assertEqual(bare.shape, (nparams, nbond_gauges))
        self.assertEqual(np.linalg.matrix_rank(np.asarray(bare)), gauge_rank)

        Q = gr.preconditioner_O(peps, projective=True, N=3)
        self.assertEqual(Q.shape, (nparams, nparams - gauge_rank - 1))
        for col, expected in zip(peps, charges):
            for (actual, _), charge in zip(col, expected):
                np.testing.assert_array_equal(actual, charge)


if __name__ == '__main__':
    unittest.main()
