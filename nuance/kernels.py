import jax.numpy as jnp
from tinygp import GaussianProcess, kernels


def Rotation(sigma, period, Q0, dQ, f):
    """
    A kernel for a rotating star: two SHO modes at ``period`` and ``period / 2``.

    Same model as ``celerite2.terms.RotationTerm``, written for tinygp. celerite2
    parameterizes each SHO term by its power ``S0`` (variance ``S0 * w0 * Q``),
    while ``tinygp.kernels.quasisep.SHO`` takes the standard deviation ``sigma``
    (variance ``sigma**2``). The total variance is ``sigma**2``, of which
    ``1 / (1 + f)`` is in the primary mode and ``f / (1 + f)`` in the secondary.
    """
    Q1 = 1 / 2 + Q0 + dQ
    w1 = (4 * jnp.pi * Q1) / (period * jnp.sqrt(4 * Q1**2 - 1))
    sigma1 = sigma / jnp.sqrt(1 + f)

    Q2 = 1 / 2 + Q0
    w2 = (8 * jnp.pi * Q2) / (period * jnp.sqrt(4 * Q2**2 - 1))
    sigma2 = sigma * jnp.sqrt(f / (1 + f))
    kernel = kernels.quasisep.SHO(w1, Q1, sigma1) + kernels.quasisep.SHO(
        w2, Q2, sigma2
    )
    return kernel


def rotation(period=None, error=None, long_scale=0.5):
    initial_params = {
        "log_period": jnp.log(period) if period is not None else jnp.log(1.0),
        "log_Q": jnp.log(100),
        "log_sigma": jnp.log(1e-1),
        "log_dQ": jnp.log(100),
        "log_f": jnp.log(2.0),
        "log_short_scale": jnp.log(1e-2),
        "log_short_sigma": jnp.log(1e-2),
        "log_long_sigma": jnp.log(1e-2),
        "log_jitter": jnp.log(1.0) if error is None else jnp.log(error),
    }

    def build_gp(params, time):
        jitter2 = jnp.exp(2 * params["log_jitter"])
        short_scale = jnp.exp(params["log_short_scale"])
        short_sigma = jnp.exp(params["log_short_sigma"])
        long_sigma = jnp.exp(params["log_long_sigma"])

        kernel = (
            Rotation(
                jnp.exp(params["log_sigma"]),
                jnp.exp(params["log_period"]),
                jnp.exp(params["log_Q"]),
                jnp.exp(params["log_dQ"]),
                jnp.exp(params["log_f"]),
            )
            + kernels.quasisep.Exp(short_scale, short_sigma)
            + kernels.quasisep.Exp(long_scale, long_sigma)
        )

        return GaussianProcess(kernel, time, diag=jitter2, mean=0.0)

    return build_gp, initial_params
