import unittest

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np

from tensormc.src import sr


class MinSRRegularizationTest(unittest.TestCase):

    def test_bare_reg_matches_full_space_ridge(self):
        rng = np.random.default_rng(7)
        ns, np_ = 7, 19
        reg = 0.13
        O = rng.normal(size=(ns, np_)) + 1j * rng.normal(size=(ns, np_))
        H = rng.normal(size=ns) + 1j * rng.normal(size=ns)
        O = jnp.asarray(O - O.mean(axis=0))
        H = jnp.asarray(H - H.mean())
        S = O.conj().T @ O + reg * jnp.eye(np_, dtype=O.dtype)
        gd = O.conj().T @ H
        T = O @ O.conj().T + reg * jnp.eye(ns, dtype=O.dtype)

        for solver in (sr.solve_svd, sr.solve_chol):
            with self.subTest(solver=solver.__name__):
                full, _ = solver(S, gd)
                y, _ = solver(T, H)
                np.testing.assert_allclose(full, O.conj().T @ y, rtol=1e-10,
                                           atol=1e-10)


if __name__ == '__main__':
    unittest.main()
