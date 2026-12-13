"""Run against an installed checkout of either PR #41228 or the candidate.
CPU only. Set JAX_PLATFORMS=cpu before importing JAX.
This checkout probe is distinct from the isolated-function experiment.
"""
import json
import jax
import jax.numpy as jnp
import numpy as np
from jax._src.random.core import _poisson_log_pmf as fn

def main():
    rng = np.random.default_rng(20261215)
    rows = []
    for name, ratio in [
        ("far", 10**rng.uniform(-35, np.log10(.49), 8192)),
        ("regular", 10**rng.uniform(np.log10(.5), 2, 8192)),
        ("central", rng.uniform(.9901, 1.0099, 8192)),
    ]:
        k = np.maximum(1, np.rint(10**rng.uniform(0, 38, len(ratio)))).astype(np.float32)
        with np.errstate(over="ignore"):
            rate = (k.astype(np.float64) * ratio).astype(np.float32)
        kd, rd = k.astype(np.float64), rate.astype(np.float64)
        f = np.finfo(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            g, h = kd / rd - 1, -kd / rd**2
        keep = ((rd > f.tiny*10) & np.isfinite(rd) & (np.abs(g) < f.max*.9)
                & (np.abs(g) > 1e-5) & (np.abs(h) < f.max*.9)
                & (np.abs(h) > 10*f.tiny))
        x, y = jnp.array(k[keep]), jnp.array(rate[keep])
        g, h = g[keep], h[keep]
        primal = np.asarray(jax.jit(jax.vmap(fn))(x, y))
        ok = np.isfinite(primal)
        m = {"region": name, "finite": int(ok.sum())}
        for label, df, ref in [
            ("grad", jax.grad(fn, 1), g),
            ("hess_rev", jax.grad(jax.grad(fn, 1), 1), h),
            ("hess_fwd", jax.jacfwd(jax.grad(fn, 1), 1), h),
        ]:
            a = np.asarray(jax.jit(jax.vmap(df))(x, y))
            err = np.abs(a.astype(np.float64)-ref)/np.abs(ref)
            m[label] = int((ok & ~(err <= 1e-5)).sum())
        rows.append(m)
    k = jnp.float32(1e38)
    rates = jnp.array([.49,.5,.99,1.,1.01,1.5,2.], dtype=jnp.float32)*k
    fixed = jax.vmap(lambda rate: fn(k,rate))
    eager, compiled = np.asarray(fixed(rates)), np.asarray(jax.jit(fixed)(rates))
    print(json.dumps({"random": rows, "constant_eager": eager.tolist(),
                      "constant_jit": compiled.tolist()}, indent=2))
    assert all(not r["grad"] and not r["hess_rev"] and not r["hess_fwd"] for r in rows)
    np.testing.assert_allclose(eager, compiled, rtol=2e-5)

if __name__ == "__main__":
    main()
