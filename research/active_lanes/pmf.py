# Function bodies transcribed from JAX PR #41228 head 01511e81047a49283b7a748a8b9067ffd60d0894 (some comments omitted).
# Uses installed JAX 0.9.0.1 private Stirling helper (body matches fetched source;
# this is not an exact checkout of the newer JAX package).
import math
import jax
import jax.numpy as jnp
from jax._src.lax import lax, control_flow as lax_control_flow
from jax._src.random import _stirling_approx_tail

def _poisson_scaled_divide(numerator, denominator):
  scale = jnp.where(denominator > jnp.finfo(denominator.dtype).max / 16, 0.0625, 1.0)
  return (numerator * scale) / (denominator * scale)

@jax.custom_jvp
def _poisson_log_rate_ratio(rate, k):
  ratio = _poisson_scaled_divide(rate, k)
  positive = ratio > 0.0
  safe_ratio = jnp.where(positive, ratio, 1.0)
  return jnp.where(positive, lax.log(safe_ratio), lax.log(rate) - lax.log(k))

@_poisson_log_rate_ratio.defjvp
def _poisson_log_rate_ratio_jvp(primals, tangents):
  rate, k = primals
  rate_dot, k_dot = tangents
  return (_poisson_log_rate_ratio(rate, k), rate_dot / rate - k_dot / k)

@jax.custom_jvp
def _poisson_regular_deviance(k, rate):
  delta = k - rate
  return k * lax.log1p(-_poisson_scaled_divide(delta, k)) + delta

@_poisson_regular_deviance.defjvp
def _poisson_regular_deviance_jvp(primals, tangents):
  k, rate = primals
  k_dot, rate_dot = tangents
  delta = k - rate
  return (_poisson_regular_deviance(k, rate),
          k_dot * lax.log1p(-_poisson_scaled_divide(delta, k))
          + rate_dot * _poisson_scaled_divide(delta, rate))

def _poisson_log_pmf(k, lam):
  """Stable Poisson log-PMF shared by rejection sampling and scipy.stats."""
  # For large lam, evaluating -lam + k * log(lam) - lgamma(k + 1)
  # directly loses all useful digits in float32. Rewrite around k ~= lam.
  safe_k = jnp.maximum(k, 1)
  delta = safe_k - lam
  relative_delta = _poisson_scaled_divide(delta, safe_k)
  small_delta = jnp.abs(relative_delta) <= 0.01

  # The central deviance is log1p(-t) + t, where t = (k - lam) / k.
  # Summing its series avoids cancellation when k is close to lam.
  stirling_k_sq = safe_k * safe_k
  asymptotic_stirling_tail = (
      1.0 / 12
      - (1.0 / 360 - 1.0 / 1260 / stirling_k_sq) / stirling_k_sq
  ) / safe_k
  stirling_tail = jnp.where(
      safe_k <= 10.0,
      _stirling_approx_tail(safe_k - 1.0),
      asymptotic_stirling_tail,
  )
  log_normalizer = (
      0.5 * (lax.log(safe_k) + math.log(2 * math.pi))
      + stirling_tail
  )

  def central_path(_):
    t = relative_delta
    series = ((((((t / 8 + 1 / 7) * t + 1 / 6) * t + 1 / 5)
                * t + 1 / 4) * t + 1 / 3) * t + 1 / 2)
    deviance = -safe_k * (t * t) * series
    return jnp.where(k == 0, -lam, deviance - log_normalizer)

  def general_path(_):
    # Mask the central polynomial and log1p arguments before evaluating them:
    # an inactive singular branch can otherwise produce NaN autodiff results.
    t = jnp.where(small_delta, relative_delta, 0.0)
    series = ((((((t / 8 + 1 / 7) * t + 1 / 6) * t + 1 / 5)
                * t + 1 / 4) * t + 1 / 3) * t + 1 / 2)
    central_deviance = -safe_k * (t * t) * series

    use_far_tail = _poisson_scaled_divide(lam, safe_k) < 0.5
    regular_rate = jnp.where(use_far_tail | small_delta | (k == 0), safe_k, lam)
    regular_deviance = _poisson_regular_deviance(safe_k, regular_rate)
    deviance = jnp.where(small_delta, central_deviance, regular_deviance)
    near_mean_log_pmf = deviance - log_normalizer

    # Use log(lam / k) in the far tail. Separate logs preserve the result
    # when the ratio underflows; mask k=0 so its derivative remains -1.
    safe_rate_for_log = jnp.where(k == 0, 1.0, lam)
    log_ratio = _poisson_log_rate_ratio(safe_rate_for_log, safe_k)
    far_tail_log_pmf = safe_k * log_ratio + delta - log_normalizer
    log_pmf = jnp.where(use_far_tail, far_tail_log_pmf, near_mean_log_pmf)
    return jnp.where(k == 0, -lam, log_pmf)

  # In the rejection sampler, large-rate candidates are almost always central.
  # A scalar conditional avoids evaluating both logarithmic tail paths when
  # every element in the vector is in that well-conditioned region.
  result = lax_control_flow.cond(
      jnp.all(small_delta), central_path, general_path, operand=None
  )
  return jnp.where(lam < 0.0, jnp.nan, result)
