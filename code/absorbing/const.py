import numpy as np
from scipy.optimize import minimize
kap=np.sqrt(12)*3.7
def sphere_max(fun,n=3,trials=4000,seed=0):
    rng=np.random.default_rng(seed); best=0
    for _ in range(trials):
        x0=rng.normal(size=n); x0/=np.linalg.norm(x0)
        r=minimize(lambda x:-abs(fun(x/np.linalg.norm(x))),x0,method='Nelder-Mead',options={'xatol':1e-12,'fatol':1e-14,'maxiter':4000})
        best=max(best,-r.fun)
    return best
# order (u,x2,x4)
mH3=sphere_max(lambda v:24*v[0]**2*v[1]-26*v[1]**2*v[2]-24*v[1]*v[2]**2)
mosc=np.abs(np.linalg.eigvalsh(np.array([[-26,0,0],[0,26,12],[0,12,0]]))).max()
mH2=np.abs(np.linalg.eigvalsh(np.array([[0,-198,78.4],[-198,0,0],[78.4,0,0]]))).max()
mG=np.abs(np.linalg.eigvalsh(np.array([[0,13,12],[13,0,0],[12,0,0]]))).max()
mEd=np.abs(np.linalg.eigvalsh(np.array([[-32,0,0],[0,20,12],[0,12,-2.6]]))).max()
print("kappa=%.5f mH3=%.6f mosc=%.5f mH2=%.5f mG=%.5f mEd=%.5f"%(kap,mH3,mosc,mH2,mG,mEd))
