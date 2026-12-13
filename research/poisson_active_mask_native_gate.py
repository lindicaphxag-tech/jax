"""Fork-only native Poisson rejection acceptance/latency gate.

Run from the patched JAX checkout with a matching jaxlib.
The baseline is the exact inverse of the candidate's local source change.
Do not interpret a run as validation of the counts-based RNG path.
"""
import inspect
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.random import core

def main():
    source = inspect.getsource(core._poisson_rejection)
    anchor = "    pending = ~(accepted | accept1 | reject)\n    t = _poisson_log_pmf(jnp.where(pending, k, lam), lam)"
    if source.count(anchor) != 1:
        raise RuntimeError("Candidate source identity check failed")
    source = source.replace(anchor, "    t = _poisson_log_pmf(k, lam)")
    source = source.replace("def _poisson_rejection(", "def _baseline_rejection(", 1)
    namespace = dict(vars(core))
    exec(compile(source, "<baseline-rejection>", "exec"), namespace)
    baseline = namespace["_baseline_rejection"]
    candidate = core._poisson_rejection
    jax.config.update("jax_enable_x64", True)
    for dtype in (np.float32, np.float64):
        for impl in ("threefry2x32", "rbg"):
            for shape, value in [
                ((256,), 1e8),
                ((8, 64), np.geomspace(10, 1e8, 64)[None, :]),
                ((8, 64), np.geomspace(10, 1e8, 8)[:, None]),
                ((8192,), 10.0),
                ((8192,), 1e8),
            ]:
                lam = jnp.asarray(value, dtype=dtype)
                timings = [[], []]
                for cap in (1, 1000):
                    for fn in (baseline, candidate):
                        jax.block_until_ready(fn(jax.random.key(0, impl=impl), lam, shape, np.dtype("int32"), cap))
                    for seed in range(12):
                        outputs = [None, None]
                        for i in ([0, 1] if seed % 2 == 0 else [1, 0]):
                            start = time.perf_counter_ns()
                            outputs[i] = jax.block_until_ready((baseline, candidate)[i](jax.random.key(seed, impl=impl), lam, shape, np.dtype("int32"), cap))
                            if cap == 1000:
                                timings[i].append((time.perf_counter_ns() - start) / 1e6)
                        np.testing.assert_array_equal(outputs[0], outputs[1])
                print(dtype, impl, shape, [statistics.median(t) for t in timings], flush=True)

if __name__ == "__main__":
    main()
