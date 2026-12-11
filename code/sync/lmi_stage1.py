import numpy as np, json
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sync")
from lmi_sync import build_P
from lmi_refine import refine
Db=np.array([0.5,0.7,0.9,0.5]); L=json.load(open(os.path.join(DATA,"lmi_final.json")))
def stage1(P,alpha,nu,k1,k3,eta):
    Q=alpha*P; Q[1,1]+=nu
    Qt=-np.abs(Q); np.fill_diagonal(Qt,np.diag(Q))           # comparison matrix (valid lower bound for e'Qe)
    l=np.abs(P)@Db; l[1]+=k1*eta; Th0=7.5*k3*eta**4
    Pa=np.abs(P)
    zc=0.5*np.linalg.solve(Qt,l); R0=np.sqrt(Th0+0.25*l@np.linalg.solve(Qt,l))
    w,U=np.linalg.eigh(Pa); Pah=U@np.diag(np.sqrt(w))@U.T
    mu=np.linalg.eigvalsh(np.linalg.solve(Pah,np.linalg.solve(Pah,Qt).T))[0]
    rho=0.5*(np.linalg.norm(Pah@zc)+R0/np.sqrt(mu))**2
    Pi=np.linalg.inv(P); return rho,np.sqrt(2*rho*np.diag(Pi))
out={}
for key in ["relatorio|0.62","x4>=0|0.62"]:
    v=L[key]; P=build_P(v['sol']['p33'],v['sol']['p34']); k1L=v['sol']['k1']; k3=v['reg0']['k3']*1.05
    for frac in (0.1,0.25,0.5):
        nu=frac*k1L; k1=k1L+nu
        for eta in (0.0,0.01):
            rho,E=stage1(P,0.62,nu,k1,k3,eta); eps=refine(k1,k3,eta,E)
            out[f"{key}|frac={frac}|eta={eta}"]=dict(k1=k1,k3=k3,rho=rho,E=E.tolist(),eps=list(eps))
            print(key,"k1=%.3g"%k1,"eta=",eta,"rho=%.4g"%rho,"E=",np.round(E,3),"-> eps=",np.round(eps,4))
json.dump(out,open(os.path.join(DATA,"lmi_stage1.json"),"w"),indent=1)
