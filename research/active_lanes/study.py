"""Local CPU reconstruction of PR #41228 PTRS, not exact upstream checkout."""
import json,time,platform
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
from jax import lax,random
from pmf import _poisson_log_pmf

def make(mode,instrument=False):
 @jax.jit
 def sample(key,lam):
    b=.931+2.53*lax.sqrt(lam); a=-.059+.02483*b
    inv_alpha=1.1239+1.1328/(b-3.4); vr=.9277-3.6224/(b-2)
    def body(carry):
      i,out,accepted,key,general=carry
      key,ku,kv=random.split(key,3)
      u=random.uniform(ku,lam.shape,lam.dtype)-.5;v=random.uniform(kv,lam.shape,lam.dtype)
      us=.5-abs(u);k=lax.floor((2*a/us+b)*u+lam+.43)
      s=lax.log(v*inv_alpha/(a/(us*us)+b));fast=(us>=.07)&(v<=vr);reject=(k<0)|((us<.013)&(v>us))
      need=~accepted&~fast&~reject
      actual=j.where(need,k,lam) if mode=='masked' else k
      if mode=='base': t=-lam+k*lax.log(lam)-lax.lgamma(k+1)
      else: t=_poisson_log_pmf(actual,lam)
      accept=fast|(~reject&(s<=t));out=j.where(accept&~accepted,k,out)
      if instrument: general+=~j.all(j.abs((j.maximum(actual,1)-lam)/j.maximum(actual,1))<=.01)
      return i+1,out,accepted|accept,key,general
    init=(j.int32(0),j.full_like(lam,-1),j.zeros(lam.shape,bool),key,j.int32(0))
    i,out,acc,key,general=lax.while_loop(lambda x:(~x[2]).any()&(x[0]<1000),body,init)
    return out,i,general
 return sample

def main():
 rng=np.random.default_rng(20261213);rows=[];fs={m:make(m) for m in ('base','head','masked')};ins={m:make(m,True) for m in ('head','masked')}
 for size in (512,8192,65536):
  for rate in (10.,100.,1e4,3e6,1e8,'mixed'):
   lam=j.asarray(np.full(size,rate,np.float32) if rate!='mixed' else np.resize(np.array([10,100,1e4,3e6,1e8],np.float32),size))
   keys=[random.key(x) for x in range(12)];stats={m:[] for m in fs};timings={m:[] for m in fs};samples={m:[] for m in fs}
   for m,fn in fs.items():jax.block_until_ready(fn(keys[0],lam))
   for key in keys:
    for m in rng.permutation(list(fs)):
     start=time.perf_counter();o,i,g=jax.block_until_ready(fs[m](key,lam));timings[m].append(time.perf_counter()-start)
     samples[m].append(np.array(o));stats[m].append(int(i))
   assert np.array_equal(samples['head'],samples['masked']), (size,rate)
   row={'size':size,'rate':rate,'equal_samples':size*len(keys)}
   for m in fs:
    arr=np.asarray(samples[m]);valid=np.asarray(lam)
    assert np.all(arr>=0)
    row[m]={'ms':float(np.median(timings[m])*1000),'iterations':sum(stats[m]),'normalized_mean':float(((arr-valid)/np.sqrt(valid)).mean()),'normalized_variance':float(((arr-valid)/np.sqrt(valid)).var())}
   for m,fn in ins.items():row[m]['general']=sum(int(fn(key,lam)[2]) for key in keys)
   rows.append(row);print(size,rate,[(m,round(row[m]['ms'],3),row[m].get('general')) for m in fs],flush=True)
 out={'jax':jax.__version__,'backend':jax.default_backend(),'platform':platform.platform(),'rows':rows,'equal_samples':sum(r['equal_samples'] for r in rows)}
 Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
