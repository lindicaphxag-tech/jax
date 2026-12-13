import numpy as np,jax,jax.numpy as j,time,json
from jax import lax
rng=np.random.default_rng(1213)
def bf(x):return j.asarray(x,dtype=j.uint16).view(j.bfloat16)
def bits(x):return np.asarray(x.view(j.uint16))
def base(w,t):return (w*t).sum(-1)
def barrier(w,t):return lax.optimization_barrier(w*t).sum(-1)
def reduced(w,t):return lax.reduce_precision(w.astype(j.float32)*t.astype(j.float32),exponent_bits=8,mantissa_bits=7).astype(j.bfloat16).sum(-1)
fs={'base':base,'barrier':barrier,'reduced':reduced};rows=[]
for n in [2,3,8,32,128]:
 for mode in ['stress','normal','mixed']:
  if mode=='stress':
   w=rng.integers(0x3700,0x3a80,(2048,n),dtype=np.uint16);w[:,0]=0x3f80
   t=rng.integers(0x0080,0x0100,(2048,n),dtype=np.uint16);t|=rng.integers(0,2,(2048,n),dtype=np.uint16)*0x8000;t[:,0]=0x8080
   w,t=bf(w),bf(t)
  elif mode=='normal':w,t=[j.asarray(rng.normal(size=(2048,n)),dtype=j.bfloat16) for _ in range(2)]
  else:
   # finite values across a wide range, avoid product overflow by restricting exponents
   w,t=[j.asarray(rng.uniform(-1,1,(2048,n))*np.exp2(rng.integers(-60,61,(2048,n)).astype(float)),dtype=j.bfloat16) for _ in range(2)]
  ref=bits(base(w,t));row={'n':n,'mode':mode,'cases':len(ref)}
  for k,f in fs.items():
   fn=jax.jit(f);out=bits(fn(w,t));row[k+'_diff']=int((out!=ref).sum());row[k+'_zero']=int((((out&0x7fff)==0)&((ref&0x7fff)!=0)).sum());
  rows.append(row);print(row,flush=True)
# Large ordinary inputs timing; warmup and sync
w,t=[j.asarray(rng.normal(size=(1024,1024)),dtype=j.bfloat16) for _ in range(2)];ts={}
for k,f in fs.items():
 fn=jax.jit(f);fn(w,t).block_until_ready();samples=[]
 for _ in range(30):
  z=time.perf_counter();fn(w,t).block_until_ready();samples.append(time.perf_counter()-z)
 ts[k]=float(np.median(samples))
res={'jax':jax.__version__,'rows':rows,'median_seconds_1024x1024':ts,'totals':{m:{k:sum(r[k] for r in rows if r['mode']==m) for k in ['cases']+[x+'_diff' for x in fs]+[x+'_zero' for x in fs]} for m in ['stress','normal','mixed']}}
print(json.dumps({k:v for k,v in res.items() if k!='rows'},indent=2));json.dump(res,open('compare_results.json','w'),indent=2)
