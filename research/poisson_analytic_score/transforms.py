import numpy as np,jax,jax.numpy as jnp,json
from full_probe import pmf
from boundary_probe import guarded_pmf
ks=np.logspace(0,38,77,dtype=np.float32);ratios=[.001,.01,.1,.2,.4,.49,.5,.6,.8,.9,1.1,1.5,2.,.991,.999,.99999,1.,1.00001,1.001,1.009];k=np.repeat(ks,len(ratios));r=(k.astype(float)*np.tile(ratios,len(ks))).astype(np.float32);x,y=jnp.array(k),jnp.array(r);old=np.asarray(jax.jit(jax.vmap(lambda k,r:pmf(k,r,False)))(x,y));new=np.asarray(jax.jit(jax.vmap(guarded_pmf))(x,y));ref=k.astype(float)/r.astype(float)-1
fwd=np.asarray(jax.jit(jax.vmap(lambda a,b:jax.jvp(lambda m:guarded_pmf(a,m),(b,),(jnp.ones_like(b),))[1]))(x,y));rev=np.asarray(jax.jit(jax.grad(lambda y:jnp.sum(jax.vmap(guarded_pmf)(x,y))))(y))
res={'cases':len(k),'primal_bitwise_match':int((old.view('uint32')==new.view('uint32')).sum()),'jvp_pass':int(np.isclose(fwd,ref,rtol=2e-5,atol=0).sum()),'grad_vmap_pass':int(np.isclose(rev,ref,rtol=2e-5,atol=0).sum())};print(res);json.dump(res,open('guarded_transforms_results.json','w'),indent=2)
