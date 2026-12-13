import json
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

jax.config.update('jax_enable_x64', True)

@jax.jit
def batch_scale(n,d):
    return lax.cond(jnp.all(d <= jnp.finfo(d.dtype).max / 16), lambda _: n/d, lambda _: (n*.0625)/lax.optimization_barrier(d*.0625), None)

@jax.jit
def element_scale(n,d):
    s=jnp.where(d > jnp.finfo(d.dtype).max / 16, 0.0625, 1.0)
    return (n*s)/lax.optimization_barrier(d*s)

out=[]
for dtype in [np.float32,np.float64]:
    f=np.finfo(dtype)
    d=np.asarray([f.tiny*2, f.tiny*4, 1., 2., f.max/4, f.max/2],dtype=dtype)
    for power in [-1,0,1]:
        ratio=2.**power
        n=np.asarray(d*ratio,dtype=dtype)
        for seed in range(16):
            p=np.random.default_rng(seed).permutation(len(d)); ds=d[p]; ns=n[p]
            b=np.asarray(batch_scale(ns,ds)); a=np.asarray(element_scale(ns,ds));
            np.testing.assert_array_equal(a,np.full_like(a,ratio))
            out.append({'dtype':str(dtype.__name__),'ratio':ratio,'seed':seed,'batch_nonfinite':int((~np.isfinite(b)).sum()),'batch_wrong':int((b!=ratio).sum()),'element_wrong':int((a!=ratio).sum()),'lanes':len(d)})
summary={'jax':jax.__version__,'numpy':np.__version__,'backend':jax.default_backend(),'cases':len(out),'lanes':sum(x['lanes'] for x in out),'batch_wrong':sum(x['batch_wrong'] for x in out),'batch_nonfinite':sum(x['batch_nonfinite'] for x in out),'element_wrong':sum(x['element_wrong'] for x in out),'raw':out}
with open('/mnt/data/poisson_mixed_range_audit/results.json','w') as f: json.dump(summary,f,indent=2)
print({k:v for k,v in summary.items() if k!='raw'})
