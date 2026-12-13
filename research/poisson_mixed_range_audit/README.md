# Independent algorithm audit — 2026-12-13

Related upstream PR: https://github.com/jax-ml/jax/pull/41228

Source PR head at archival time: `ddc990af0957178cebd9bdc94b6c5e92752685f0`.

96 configurations, 576 scalar lanes; batch scaling 192 non-finite results, per-element scaling 0 mismatches. Source-equivalent private-helper probe on JAX 0.9.0.1 / NumPy 2.3.5 CPU, not official PR CI or a public API failure.

## Original evidence

`repro.py` and `results.json` preserve the exact bytes of the local audit archive. The original script contains an absolute output path. Run a temporary copy with only that path changed, to avoid overwriting recorded results:

```bash
cd research/poisson_mixed_range_audit
sha256sum -c SHA256SUMS
python - <<'PY'
from pathlib import Path
p = Path("repro.py")
s = p.read_text().replace("/mnt/data/poisson_mixed_range_audit/results.json", "reproduced.json")
Path("reproduce_local.py").write_text(s)
PY
python reproduce_local.py
```

Timing values may vary by hardware and runtime. Original results are not regenerated on upload. This fork-only research branch intentionally keeps raw research files out of the upstream PR diff. No maintainer acceptance or merge is implied.
