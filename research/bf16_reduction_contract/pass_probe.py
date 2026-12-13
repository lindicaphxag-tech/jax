import jax,jax.numpy as j
from jax import lax
import numpy as np,sys,json,os

def bf(x):return j.array(x,dtype=j.uint16).view(j.bfloat16)
def bits(x):return np.asarray(x.view(j.uint16))
def base(w,t):return (w*t).sum(-1)
def barrier(w,t):return lax.optimization_barrier(w*t).sum(-1)
def bitcast(w,t):return (w*t).view(j.uint16).view(j.bfloat16).sum(-1)
def reduced(w,t):return lax.reduce_precision(w.astype(j.float32)*t.astype(j.float32),exponent_bits=8,mantissa_bits=7).astype(j.bfloat16).sum(-1)
w=bf([0x3f80,0x3913,0x3a24]);t=bf([0x8080,0xb0,0x80f0]);res={}
for name,fn in [('base',base),('barrier',barrier),('bitcast',bitcast),('reduced',reduced)]:
 c=jax.jit(fn).lower(w,t).compile();res[name]=hex(int(bits(c(w,t))));open(f'{sys.argv[1]}_{name}.hlo','w').write(c.as_text())
print(json.dumps({'version':jax.__version__,'flags':os.getenv('XLA_FLAGS'),'result':res}))
