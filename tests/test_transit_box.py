import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pytest

from nuance import core


@pytest.mark.parametrize("epoch", [0.2, 2.4])
def test_transit_box_symmetric_in_every_transit(epoch):
    period, duration = 1.1, 0.04
    time = np.arange(0.0, 4.0, 2.0 / 60 / 24)
    model = np.asarray(core.transit_box(time, epoch, duration, period))
    centers = epoch + period * np.arange(-3, 4)
    for t0 in centers[(centers > duration) & (centers < time[-1] - duration)]:
        dt = time - t0
        before = np.sum(model[(dt > -duration / 2) & (dt < 0)] == -1)
        after = np.sum(model[(dt >= 0) & (dt < duration / 2)] == -1)
        assert before > 0 and abs(before - after) <= 1
        expected = (np.abs(dt) < duration / 2).sum()
        assert np.sum(model[np.abs(dt) < duration] == -1) == expected


def test_transit_box_single():
    time = np.linspace(0, 1, 1001) + 3000.0  # BJD-like offset
    model = np.asarray(core.transit_box(time, 3000.5, 0.1))
    np.testing.assert_array_equal(model, -(np.abs(time - 3000.5) < 0.05).astype(float))


def test_transit_box_period_none_in_solve():
    # core.solve calls model(..., period=None) for single events
    time = np.linspace(0, 1, 1001)
    flux = 1.0 + 1e-3 * np.asarray(core.transit_box(time, 0.5, 0.1))
    depth, _, _ = core.solve(time, flux, model=core.transit_box)(0.5, 0.1)
    np.testing.assert_allclose(depth, 1e-3, rtol=1e-3)
