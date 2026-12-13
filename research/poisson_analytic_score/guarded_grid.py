import numpy as np,json,jax,jax.numpy as jnp
from boundary_probe import guarded_pmf
ks=np.logspace(0,38,77,dtype=np.float32);ratios=[.001,.01,.1,.2,.4,.49,.5,.6,.8,.9,1.1,1.5,2.,.991,.999,.99999,1.,1.00001,1.001,1.009];k=np.repeat(ks,len(ratios));r=(k.astype(float)*np.tile(ratios,len(ks))).astype(np.float32);x,y=jnp.array(k),jnp.array(r);refs=[k.astype(float)/r.astype(float)-1,-(k.astype(float)/r.astype(float))/r.astype(float)];g=jax.grad(guarded_pmf,1);h=jax.grad(g,1);out={}
for i,f in enumerate([g,h]):
 m=np.isfinite(refs[i])&(abs(refs[i])<=np.finfo(np.float32).max)&((abs(refs[i])>=np.finfo(np.float32).tiny)|(refs[i]==0));v=np.asarray(jax.jit(jax.vmap(f))(x,y));out[f'd{i+1}']={'passed':int((np.isclose(v,refs[i],rtol=2e-5,atol=0)&m).sum()),'eligible':int(m.sum())}
print(out);json.dump(out,open('guarded_grid_results.json','w'),indent=2)
