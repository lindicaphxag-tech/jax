import numpy as np, json
import jax,jax.numpy as jnp
from jax import custom_jvp
from jax.custom_derivatives import SymbolicZero
from probe import score
from full_probe import pmf

@custom_jvp
def guarded_pmf(k,r):return pmf(k,r,False)
def guarded_jvp(primals,tangents):
    k,r=primals;dk,dr=tangents;result=jnp.zeros_like(k+r)
    if not isinstance(dk,SymbolicZero):
        _,dy=jax.jvp(lambda x:pmf(x,r,False),(k,),(jnp.ones_like(k),));result=result+dk*dy
    if not isinstance(dr,SymbolicZero):
        ok=(k>=0)&(r>0)&jnp.isfinite(k)&jnp.isfinite(r)
        # Neutralize inactive inputs before differentiation, then select fallback.
        kk=jnp.where(ok,k,1.);rr=jnp.where(ok,r,1.)
        rk=jnp.where(ok,1.,k);rt=jnp.where(ok,1.,r)
        _,old=jax.jvp(lambda x:pmf(rk,x,False),(rt,),(jnp.ones_like(rt),))
        analytic=jnp.where(kk==0,-jnp.ones_like(rr),score(jnp.maximum(kk,1),rr))
        result=result+dr*jnp.where(ok,analytic,old)
    return guarded_pmf(k,r),result

guarded_pmf.defjvp(guarded_jvp,symbolic_zeros=True)

def main():
    old=lambda k,r:pmf(k,r,False)
    cases=[(0.,0.),(1.,0.),(0.,1.),(0.,1e38),(1.,-1.),(0.,-1.),(1.,float('inf')),(float('inf'),1.),(1.,float('nan')),(float('nan'),1.)]
    rows=[]
    for k,r in cases:
        k,r=jnp.float32(k),jnp.float32(r)
        g=[float(jax.jit(jax.grad(f,1))(k,r)) for f in (old,guarded_pmf)]
        v=[float(jax.jit(f)(k,r)) for f in (old,guarded_pmf)]
        rows.append({'k':str(float(k)),'rate':str(float(r)),'primal':[str(x) for x in v],'d1':[str(x) for x in g],'primal_equal':bool(np.isclose(*v,equal_nan=True,rtol=0,atol=0)),'grad_equal':bool(np.isclose(*g,equal_nan=True,rtol=0,atol=0))})
    # Moderate-range mixed first derivatives, JVP and Hessian symmetry (mathematical extension).
    x=jnp.array([[1.,.2],[2.,1.5],[10.,10.],[100.,100.4],[1e4,9990.]],dtype=jnp.float32)
    def func(f,z):return f(z[0],z[1])
    ref=np.asarray(jax.jit(jax.vmap(jax.grad(lambda z:func(old,z))))(x))
    got=np.asarray(jax.jit(jax.vmap(jax.grad(lambda z:func(guarded_pmf,z))))(x))
    H=np.asarray(jax.jit(jax.vmap(jax.hessian(lambda z:func(guarded_pmf,z))))(x))
    out={'boundary_cases':rows,'mixed_first_max_abs_difference':float(np.max(abs(ref-got))),'hessian_max_asymmetry':float(np.max(abs(H-np.swapaxes(H,1,2)))),'mixed_finite_hessians':int(np.isfinite(H).all(axis=(1,2)).sum())}
    print(json.dumps(out,indent=2));json.dump(out,open('boundary_results.json','w'),indent=2)
if __name__=='__main__':main()
