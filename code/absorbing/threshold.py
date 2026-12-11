import numpy as np
from samplecheck import parts, grads, f, ss, db
rng=np.random.default_rng(2)
for E in [1e3,3e3,1e4,3e4,1e5,3e5,1e6]:
    worst=-np.inf
    for _ in range(60000):
        v=rng.normal(size=3); v/=np.linalg.norm(v); u,x2,x4=np.sqrt(E)*v
        x3=rng.choice([rng.uniform(-0.11,0.2*ss*E), rng.uniform(0.5*ss*E,2*ss*E), rng.uniform(0,20*E)])
        x=np.array([u/np.sqrt(12),x2,x3,x4]); d=db*rng.choice([-1,1],size=4)
        VB,VA=parts(x); gB,gA=grads(x); fx=f(x,d)
        val=gB@fx if VB>VA else gA@fx; worst=max(worst,val/E)
    print("E=%.0e  max dV/dt / E = %+.3f"%(E,worst))
