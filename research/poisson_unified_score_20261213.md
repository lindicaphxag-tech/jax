# Unified Poisson score and constant-denominator investigation

Date: 2026-12-13. Base PR head 01511e81047a49283b7a748a8b9067ffd60d0894.
Candidate source: e2b5c8c7d18c0540b1699769cb9e42da9919eb4a.

Local evidence: isolated source functions with installed JAX 0.9.0.1 CPU;
not a full checkout, upstream CI, or new merge. Seed 20261215. 8192 pairs
per region, exclude nonfinite rates, near-zero first derivatives and
non-normal or unrepresentable reference second derivatives. Error
threshold relative 1e-5. Same finite primal count in both methods.

| Region | Cases | Old reverse H | Old mixed H | Candidate reverse H | Candidate mixed H |
|---|---:|---:|---:|---:|---:|
| far | 6410 | 972 | 972 | 0 | 0 |
| regular | 7613 | 3649 | 3643 | 0 | 0 |
| central | 7950 | 358 | 287 | 0 | 0 |

All first derivatives pass in both methods; all 21973 dynamic-operand
forward outputs match bitwise in the isolated experiment.

With a captured constant count 1e38 and rate multipliers
[.49,.5,.99,1,1.01,1.5,2], the base isolated JIT kernel returns
-44.66805 for all seven values; eager values range down to -3.0685283e37.
The candidate using an optimization barrier on the scaled denominator
recovers JIT values [-2.0334988e37,-1.9314718e37,-5.0336394e33,
-44.668053,-4.9669020e33,-9.4534948e36,-3.0685280e37].
This is an older-runtime compiler interaction, not proof of a current
XLA bug. The separately added full-checkout probe is not yet run.

Limitations: subnormal second derivatives can still flush to zero on
CPU. The central custom JVP uses the analytic derivative of the target
deviance rather than differentiating the finite polynomial exactly.
Count/mixed tangents, device portability, performance, full public API
regressions and maintainer preference remain open. Do not replace the
active PR branch automatically. AI-assisted code and investigation.
