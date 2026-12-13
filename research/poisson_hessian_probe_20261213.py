"""Exact-checkout probe for positive far-tail Poisson AD.
Run separately on the original PR head, newer PR head, and research branch.
The local reference experiment used isolated source functions on JAX 0.9.0.1,
not the full current checkout.
"""
import json
import jax
import jax.numpy as jnp
import numpy as np
from jax._src.random.core import _poisson_log_pmf as fn


def main():
    rng = np.random.default_rng(20261214)
    n = 8192
    k = np.maximum(1, np.rint(10**rng.uniform(0, 38, n))).astype(np.float32)
    rate = np.asarray(10**rng.uniform(-30, 37, n), np.float32)
    kd, rd = k.astype(np.float64), rate.astype(np.float64)
    ref1, ref2 = kd / rd - 1, -kd / (rd * rd)
    f32 = np.finfo(np.float32)
    keep = ((rd / kd < .5) & (ref1 < .9 * f32.max)
            & (np.abs(ref2) < .9 * f32.max)
            & (np.abs(ref2) > 10 * f32.tiny))
    x, y = jnp.array(k[keep]), jnp.array(rate[keep])
    ref1, ref2 = ref1[keep], ref2[keep]
    p = np.asarray(jax.jit(jax.vmap(fn))(x, y))
    ok = np.isfinite(p)
    result = {"generated": n, "finite_primal": int(ok.sum())}
    for label, df, ref in [
        ("grad", jax.grad(fn, 1), ref1),
        ("hessian_rev", jax.grad(jax.grad(fn, 1), 1), ref2),
        ("hessian_fwd", jax.jacfwd(jax.grad(fn, 1), 1), ref2),
    ]:
        a = np.asarray(jax.jit(jax.vmap(df))(x, y))
        err = np.abs(a.astype(np.float64) - ref) / np.abs(ref)
        result[label] = {
            "nonfinite": int((ok & ~np.isfinite(a)).sum()),
            "zero": int((ok & (a == 0)).sum()),
            "wrong_1e-5": int((ok & ~(err <= 1e-5)).sum()),
        }
    print(json.dumps(result, indent=2))
    assert all(result[key]["wrong_1e-5"] == 0
               for key in ("grad", "hessian_rev", "hessian_fwd")), result


if __name__ == "__main__":
    main()
