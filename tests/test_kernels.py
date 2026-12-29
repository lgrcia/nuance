import jax
import numpy as np
import pytest

from nuance.kernels import Rotation

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize(
    "sigma, period, Q0, dQ, f",
    [(0.1, 1.0, 100.0, 100.0, 2.0), (0.015, 0.65, 2.0, 5.0, 0.3)],
)
def test_rotation_variance(sigma, period, Q0, dQ, f):
    # total variance of the rotation kernel is sigma**2
    kernel = Rotation(sigma, period, Q0, dQ, f)
    x = np.array([0.0])
    np.testing.assert_allclose(kernel(x, x)[0, 0], sigma**2, rtol=1e-10)


def test_rotation_matches_celerite2():
    celerite2 = pytest.importorskip("celerite2")
    sigma, period, Q0, dQ, f = 0.015, 0.65, 2.0, 5.0, 0.3
    tau = np.linspace(0.0, 5.0, 200)
    expected = celerite2.terms.RotationTerm(
        sigma=sigma, period=period, Q0=Q0, dQ=dQ, f=f
    ).get_value(tau)
    kernel = Rotation(sigma, period, Q0, dQ, f)
    got = np.asarray(kernel(np.array([0.0]), tau))[0]
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-14)
