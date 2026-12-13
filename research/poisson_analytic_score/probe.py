import jax, jax.numpy as jnp
from jax import lax, custom_jvp
import numpy as np, json

def div(numerator,denominator):
    scale=jnp.where(denominator>jnp.finfo(denominator.dtype).max/16,.0625,1.)
    return (numerator*scale)/lax.optimization_barrier(denominator*scale)

@custom_jvp
def log_ratio(rate,k):
    ratio=div(rate,k);positive=ratio>0.;safe=jnp.where(positive,ratio,1.)
    return jnp.where(positive,lax.log(safe),lax.log(rate)-lax.log(k))
@log_ratio.defjvp
def lrj(primals,tangents):
    rate,k=primals;dr,dk=tangents
    return log_ratio(rate,k),dr/rate-dk/k

def old_far(k,rate):return k*log_ratio(rate,k)+(k-rate)

@custom_jvp
def score(k,rate):return div(k-rate,rate)
@score.defjvp
def score_jvp(primals,tangents):
    k,r=primals;dk,dr=tangents
    return score(k,r),dk*div(jnp.ones_like(r),r)-dr*div(div(k,r),r)

@custom_jvp
def new_far(k,rate):return old_far(k,rate)
@new_far.defjvp
def far_jvp(primals,tangents):
    k,r=primals;dk,dr=tangents
    return new_far(k,r),dk*log_ratio(r,k)+dr*score(k,r)

@custom_jvp
def old_regular(k,r):
    delta=k-r;return k*lax.log1p(-div(delta,k))+delta
@old_regular.defjvp
def orj(primals,tangents):
    k,r=primals;dk,dr=tangents;delta=k-r
    return old_regular(k,r),dk*lax.log1p(-div(delta,k))+dr*div(delta,r)
@custom_jvp
def new_regular(k,r):return old_regular(k,r)
@new_regular.defjvp
def nrj(primals,tangents):
    k,r=primals;dk,dr=tangents;delta=k-r
    return new_regular(k,r),dk*lax.log1p(-div(delta,k))+dr*score(k,r)
