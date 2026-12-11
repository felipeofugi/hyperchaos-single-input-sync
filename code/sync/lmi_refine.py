import numpy as np, json
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sync")
from lmi_sync import build_P
a,b,c,h,m,n=16,0.5,10,6,18,5; k,r,be,d=3.7,22,-10,1.3; g=h/b*k; p1=12
M1,M2,M3,M4=3.5,20.0,272.0,26.0; Db=np.array([0.5,0.7,0.9,0.5])
def refine(k1,k3,eta,E,iters=500):
    E1,E2,E3,E4=E; Th0=7.5*k3*eta**4
    for it in range(iters):
        B2=k1*eta+h*(M1*E3+M3*E1+E1*E3)+abs(r)*E4+Db[1]
        e2=min(E2,(B2+np.sqrt(B2**2+4*(k1-c)*Th0))/(2*(k1-c)))
        e3=min(E3,(m*(2*M2+e2)*e2+Db[2])/n)
        B1=h*(M2*e3+M3*e2+e2*e3)+p1*k*M4*e2+p1*Db[0]; B4=(g*M1+abs(be))*e2+Db[3]
        y1=(B1+np.sqrt(B1**2+a*p1*B4**2/d))/(2*a*p1); y4=(B4+np.sqrt(B4**2+d*B1**2/(a*p1)))/(2*d)
        rho14=0.5*(p1*y1**2+y4**2); e1=min(E1,np.sqrt(2*rho14/p1)); e4=min(E4,np.sqrt(2*rho14))
        new=(e1,e2,e3,e4)
        if max(abs(np.array(new)-np.array((E1,E2,E3,E4))))<1e-13: break
        E1,E2,E3,E4=new
    return new
if __name__=="__main__":
    L=json.load(open(os.path.join(DATA,"lmi_final.json")))
    res={}
    for key in ["relatorio|0.62","relatorio|0.1","x4>=0|0.62"]:
        v=L[key]; k1=v['sol']['k1']; k3=v['reg0']['k3']*1.05
        for eta,reg in ((0.0,'reg0'),(0.01,'reg1')):
            eps=refine(k1,k3,eta,v[reg]['ebound'])
            res[f"{key}|eta={eta}"]=dict(k1=k1,k3=k3,E=v[reg]['ebound'],eps=list(eps))
            print(key,"eta=",eta,"k1=%.4g k3=%.4g"%(k1,k3),"eps=",np.round(eps,4))
    json.dump(res,open(os.path.join(DATA,"lmi_refine.json"),"w"),indent=1)
