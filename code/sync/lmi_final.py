"""Final LMI design + independent verification + absorbing region with the LMI matrix P."""
import numpy as np, itertools, json
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sync")
from lmi_sync import solve, build_P, A, Dq, E, n, d, c
Db=np.array([0.5,0.7,0.9,0.5]); theta=0.25
boxes={"relatorio":[(-3.5,3.5),(-20,20),(0,272),(-26,26)],
       "x4>=0":[(-3.5,3.5),(-20,20),(0,272),(0,26)]}
def verify(sol,box,alpha,nsamp=20000,seed=0):
    P=build_P(sol['p33'],sol['p34']); k1=sol['k1']
    def M(x):
        Mx=P@(A+Dq(x)); Mx=0.5*(Mx+Mx.T); Mx[1,1]-=k1
        Mx[2,2]+=theta*n*P[2,2]; Mx[3,3]+=theta*d*P[3,3]
        return Mx+alpha*P
    worst_v=max(np.linalg.eigvalsh(M(v)).max() for v in itertools.product(*box))
    rng=np.random.default_rng(seed); lo=np.array([b[0] for b in box]); hi=np.array([b[1] for b in box])
    worst_s=max(np.linalg.eigvalsh(M(lo+(hi-lo)*rng.random(4))).max() for _ in range(nsamp))
    return worst_v,worst_s,np.linalg.eigvalsh(P).min()
def region(sol,alpha,eta):
    P=build_P(sol['p33'],sol['p34']); k1=sol['k1']; Pi=np.linalg.inv(P)
    p33,p34,p44=sol['p33'],sol['p34'],P[3,3]
    k3=32/3*(81*p33/(theta*n)+81*p34**2/(theta*d*p44))
    dPd=max(np.array(s)*Db@P@(np.array(s)*Db) for s in itertools.product((-1,1),repeat=4))
    beta=np.sqrt(dPd)+k1*eta*np.sqrt(Pi[1,1]); Th0=7.5*k3*eta**4
    s=(beta+np.sqrt(beta**2+4*alpha*Th0))/(2*alpha)          # bound on sqrt(2V)
    rho=0.5*s**2; eb=np.sqrt(2*rho*np.diag(Pi))
    return dict(k3=k3,beta=beta,rho=rho,ebound=eb.tolist())
if __name__=="__main__":
    out={}
    for bn,box in boxes.items():
        for alpha in (0.1,0.25,0.5,0.62,0.9):
            sol=solve(box,alpha)
            if sol is None: print(bn,alpha,"infeasivel"); continue
            sol['k1']*=1.02        # 2% margin above the LMI optimum
            wv,ws,pmin=verify(sol,box,alpha)
            r0=region(sol,alpha,0.0); r1=region(sol,alpha,0.01)
            sold=solve(box,alpha,diag_only=True)
            out[f"{bn}|{alpha}"]=dict(sol=sol,maxeig_vertices=wv,maxeig_samples=ws,minP=pmin,reg0=r0,reg1=r1,k1_diag=None if sold is None else sold['k1'])
            print("%-9s alpha=%.2f k1=%.4g (diag P: %s) p33=%.3g p34=%.3g | max eig vert=%.2e amostras=%.2e minP=%.2g | k3=%.4g | |e|<= eta0 %s  eta.01 %s"%(
                bn,alpha,sol['k1'],"%.4g"%sold['k1'] if sold else "inviavel",sol['p33'],sol['p34'],wv,ws,pmin,r0['k3'],np.round(r0['ebound'],3),np.round(r1['ebound'],2)))
    json.dump(out,open(os.path.join(DATA,"lmi_final.json"),"w"),indent=1,default=float)
