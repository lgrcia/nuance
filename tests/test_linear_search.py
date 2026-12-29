import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
from tinygp import GaussianProcess, kernels

from nuance import core, linear_search

error = 1e-3
time = np.linspace(0, 2.0, 1000)
gp = GaussianProcess(kernels.quasisep.Exp(1e2, 1e-3), time, diag=error**2)
flux = (
    1.0
    + 2e-3 * core.transit(time, 0.5, 0.05)
    + error * np.random.default_rng(0).normal(size=time.size)
)
epochs = time[::50]
durations = np.array([0.03, 0.05])


def test_custom_model_is_used():
    default = linear_search(time, flux, gp=gp, progress=False)(epochs, durations)
    doubled = linear_search(
        time,
        flux,
        gp=gp,
        model=lambda t, e, d, period=None: 2.0 * core.transit(t, e, d, period),
        progress=False,
    )(epochs, durations)
    # a model twice as deep must give half the depth (first entry holds ll0)
    np.testing.assert_allclose(doubled[1][1:], default[1][1:] / 2, rtol=1e-6)


def test_positive_false():
    ll, depths, _ = linear_search(time, flux, gp=gp, positive=False, progress=False)(
        epochs, durations
    )
    assert np.all(np.isfinite(ll))
    assert np.any(depths < 0)
