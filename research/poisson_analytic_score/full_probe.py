import math, json
import numpy as np
import jax,jax.numpy as jnp
from jax import lax
from jax._src.random import _stirling_approx_tail
from probe import div,log_ratio,old_far,new_far,old_regular,new_regular

def pmf(k,lam,candidate=False):
    safe_k=jnp.maximum(k,1);delta=safe_k-lam;relative_delta=div(delta,safe_k);small_delta=jnp.abs(relative_delta)<=.01
    sq=safe_k*safe_k
    stirling_tail=jnp.where(safe_k<=10.,_stirling_approx_tail(safe_k-1.),(1./12-(1./360-1./1260/sq)/sq)/safe_k)
    norm=.5*(lax.log(safe_k)+math.log(2*math.pi))+stirling_tail
    def central_dev(t):
        series=((((((t/8+1/7)*t+1/6)*t+1/5)*t+1/4)*t+1/3)*t+1/2)
        return -safe_k*(t*t)*series
    def central(_):return jnp.where(k==0,-lam,central_dev(relative_delta)-norm)
    def general(_):
        t=jnp.where(small_delta,relative_delta,0.);cd=central_dev(t)
        far=div(lam,safe_k)<.5;rr=jnp.where(far|small_delta|(k==0),safe_k,lam)
        reg=(new_regular if candidate else old_regular)(safe_k,rr);near=jnp.where(small_delta,cd,reg)-norm
        sr=jnp.where(k==0,1.,lam)
        ft=(new_far(safe_k,sr) + jnp.where(k==0,sr-lam,0.) if candidate else safe_k*log_ratio(sr,safe_k)+delta)-norm
        return jnp.where(k==0,-lam,jnp.where(far,ft,near))
    return jnp.where(lam<0.,jnp.nan,lax.cond(jnp.all(small_delta),central,general,None))
