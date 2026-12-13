import json
import numpy as np
import jax,jax.numpy as jnp
from jax import lax
rng=np.random.default_rng(1213)
def bf(x):return jnp.asarray(x,dtype=jnp.uint16).view(jnp.bfloat16)
def bits(x):return np.asarray(x.view(jnp.uint16))
def base(w,t):return (w*t).sum(-1)
def barrier(w,t):return lax.optimization_barrier(w*t).sum(-1)
rows=[]
for n in (2,3,8,32):
    w=rng.integers(0x3700,0x3a80,(2048,n),dtype=np.uint16);w[:,0]=0x3f80
    t=rng.integers(0x0080,0x0100,(2048,n),dtype=np.uint16);t|=rng.integers(0,2,(2048,n),dtype=np.uint16)*0x8000;t[:,0]=0x8080
    w,t=bf(w),bf(t);ref=bits(base(w,t));a=bits(jax.jit(base)(w,t));b=bits(jax.jit(barrier)(w,t));
    rows.append({'length':n,'cases':len(ref),'base_diff':int((a!=ref).sum()),'barrier_diff':int((b!=ref).sum()),'base_zero_from_nonzero':int((((a&0x7fff)==0)&((ref&0x7fff)!=0)).sum()),'barrier_zero_from_nonzero':int((((b&0x7fff)==0)&((ref&0x7fff)!=0)).sum())})
    for label,f in [('base',base),('barrier',barrier)]:open(f'{label}_{n}.hlo','w').write(jax.jit(f).lower(w,t).compile().as_text())
w=bf([0x3f80,0x3913,0x3a24]);t=bf([0x8080,0xb0,0x80f0]);res={'jax_version':jax.__version__,'backend':jax.default_backend(),'minimal_bits':{'eager':hex(int(bits(base(w,t)))),'jit':hex(int(bits(jax.jit(base)(w,t)))),'barrier':hex(int(bits(jax.jit(barrier)(w,t))))},'rows':rows};print(json.dumps(res,indent=2));json.dump(res,open('compiler_results.json','w'),indent=2)
