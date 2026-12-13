# Exploratory far-tail adjoint candidate

Original PR: https://github.com/jax-ml/jax/pull/41228
Source head audited: 2beab456411d0e1bc55285a7aba997acf96eb156.
Candidate production source commit: 770086be193a354c8ab195628bb94ea897a7e367.

An isolated transcription of the fetched function body ran on Linux CPU,
installed JAX/jaxlib 0.9.0.1, not a full checkout of the newer PR source.
The installed Stirling helper body matches the fetched helper.

The far-tail deviance is k*log(mu/k)+k-mu. Reverse mode through the log of a
quotient may form k/(mu/k) before division by k. That intermediate overflows
even if k/mu-1 is representable. At k=1e20, mu=1e-10 (both float32), the original
isolated PR kernel returns a finite log-PMF near -6.80776e21 and an infinite
rate gradient; the candidate returns about 1e30.
A custom JVP for the far-tail deviance preserves the ratio-based forward
expression and computes the analytic derivative directly.

Seed 20261213, 4096 generated positive float32 pairs, restrict to far tail
and representable expected first derivative and finite forward value:
- 2239 finite cases in each implementation.
- Original nonfinite rate gradients: 1012; candidate: 0.
- Original relative derivative error >1e-5 or nonfinite: 1012; candidate: 0.
- Finite forward outputs bitwise equal: 2239/2239 (both isolated functions).

A separate-log-only alternative fixes the shown first derivative but worsens
forward absolute errors in the existing k=1e9 regression panel (up to ~1449
log units versus ~55 for the ratio formula), so it was rejected.

Known limitations: extreme second derivative still underflows (e.g. count
1e38, rate 1e37; expected about -1e-36). Mixed tangents at zero rate, public
API behavior, full checkout tests, dtype/device portability, and performance
need independent validation. The added checkout probe has not been run on the
full PR checkout here. This branch is intentionally NOT the upstream PR head
and is not represented as merge-ready. AI-assisted numerical investigation.

No author credit or external acceptance is claimed.
