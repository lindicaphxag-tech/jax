"""Run against a checkout of the candidate or original PR head, on CPU.

Usage: JAX_PLATFORMS=cpu python research/poisson_far_tail_adjoint_20261213.py
No network, model weights, or GPU required once JAX is installed.
"""
import json
import jax
import jax.numpy as jnp
import numpy as np

from jax._src.random.core import _poisson_log_pmf


def main():
    rng = np.random.default_rng(20261213)
    n = 4096
    k = np.float32(np.maximum(1, np.rint(10**rng.uniform(0, 37, n))))
    mu = np.float32(10**rng.uniform(-30, 37, n))
    kd, md = k.astype(np.float64), mu.astype(np.float64)
    derivative = kd / md - 1
    keep = (md / kd < .5) & (np.abs(derivative) < np.finfo(np.float32).max * .9)
    k, mu, derivative = k[keep], mu[keep], derivative[keep]
    x, y = jnp.asarray(k), jnp.asarray(mu)
    primal = np.asarray(jax.jit(jax.vmap(_poisson_log_pmf))(x, y))
    grad = np.asarray(jax.jit(jax.vmap(jax.grad(_poisson_log_pmf, 1)))(x, y))
    ok = np.isfinite(primal)
    errors = np.abs(grad.astype(np.float64) - derivative) / np.abs(derivative)
    result = dict(count=int(ok.sum()), nonfinite_gradient=int((ok & ~np.isfinite(grad)).sum()), inaccurate_gradient=int((ok & ~(errors <= 1e-5)).sum()), total_generated=n)
    print(json.dumps(result, indent=2))
    assert result["inaccurate_gradient"] == 0, result


if __name__ == "__main__":
    main()
