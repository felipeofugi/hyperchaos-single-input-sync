import numpy as np, json
from scipy.optimize import minimize
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sync")
a,b,c,h,m,n=16,0.5,10,6,18,5; k,r,be,d=3.7,22,-10,1.3; g=h/b*k
M1,M2,M3,M4=3.5,20.0,272.0,26.0          # Omega_M constants (numerical sup x 1.15)
Dm=np.array([0.2,0.3,0.5,0.2]); Dsl=np.array([0.3,0.4,0.4,0.3]); Db=Dm+Dsl
thc=0.25; p1=h/b; p4=1.0
G1=p1*k*M4; G4=g*M1+abs(r+be)
def Qm(K1,p3):
    G3=2*m*p3*M2+h*M1
    return np.array([[a*p1,-G1/2,-h*M2/2,0],[-G1/2,K1-c,-G3/2,-G4/2],[-h*M2/2,-G3/2,(1-thc)*n*p3,0],[0,-G4/2,0,d]])
def K1min(p3):
    Q0=Qm(0,p3); idx=[0,2,3]; Qr=Q0[np.ix_(idx,idx)]
    if np.linalg.eigvalsh(Qr)[0]<=0: return np.inf
    gv=Q0[1,idx]; return c+gv@np.linalg.solve(Qr,gv)
p3lim=(h*M2/2)**2/(a*p1*(1-thc)*n)
ps=np.linspace(p3lim*1.001,60,4000); ks=np.array([K1min(p) for p in ps]); i=int(np.argmin(ks))
print("p3 > %.4f ; optimum p3=%.3f K1min=%.4e"%(p3lim,ps[i],ks[i]))
p3=float('%.3g'%ps[i]); K1=float('%.2g'%(1.5*K1min(p3))); K3min=8/3*m**2*p3/(thc*n); K3=float('%.2g'%(1.05*K3min))
print("chosen p3=%g K1=%g (min %.4g) K3=%g (min %.4g)"%(p3,K1,K1min(p3),K3,K3min))
def stage1(K1,K3,eta):
    P=np.diag([p1,1,p3,p4]); Q=Qm(K1,p3)
    l=np.array([p1*Db[0],Db[1]+K1*eta,p3*Db[2],Db[3]]); Th0=7.5*K3*eta**4
    zc=0.5*np.linalg.solve(Q,l); R0=np.sqrt(Th0+0.25*l@np.linalg.solve(Q,l))
    Ph=np.diag(1/np.sqrt(np.diag(P))); mu=np.linalg.eigvalsh(Ph@Q@Ph)[0]
    rho_bar=0.5*(np.sqrt(zc@P@zc)+R0/np.sqrt(mu))**2
    E=np.sqrt(2*rho_bar/np.diag(P))
    return dict(lamQ=np.linalg.eigvalsh(Q)[0],mu=mu,gamma=2*mu,rho_bar=rho_bar,E=E,l=l,Th0=Th0,zc=zc,R0=R0)
def stage2(K1,K3,eta,E,iters=200):
    E1,E2,E3,E4=E
    hist=[]
    for it in range(iters):
        B2=K1*eta+h*(M1*E3+M3*E1+E1*E3)+abs(r)*E4+Db[1]
        C0=7.5*K3*eta**4
        e2=(B2+np.sqrt(B2**2+4*(K1-c)*C0))/(2*(K1-c)); e2=min(e2,E2)
        e3=min(E3,(m*(2*M2+e2)*e2+Db[2])/n)
        B1=h*(M2*e3+M3*e2+e2*e3)+p1*k*M4*e2+p1*Db[0]
        B4=(g*M1+abs(be))*e2+Db[3]
        y1=(B1+np.sqrt(B1**2+a*p1*B4**2/d))/(2*a*p1); y4=(B4+np.sqrt(B4**2+d*B1**2/(a*p1)))/(2*d)  # box containing {a p1 e1^2+d e4^2 <= B1|e1|+B4|e4|}
        rho14=0.5*(p1*y1**2+y4**2)
        e1=min(E1,np.sqrt(2*rho14/p1)); e4=min(E4,np.sqrt(2*rho14))
        new=(e1,e2,e3,e4); hist.append(new)
        if max(abs(np.array(new)-np.array((E1,E2,E3,E4))))<1e-12: break
        E1,E2,E3,E4=new
    return dict(eps=new,rho14=rho14,iters=it+1)
out={'p3':p3,'K1':K1,'K1min':K1min(p3),'K3':K3,'K3min':K3min,'M':[M1,M2,M3,M4],'Db':Db.tolist(),'thc':thc,'p3lim':p3lim}
for eta in [0.0,0.005,0.01,0.02,0.05]:
    s1=stage1(K1,K3,eta); s2=stage2(K1,K3,eta,s1['E'])
    print("eta=%.3f gamma=%.3f rho_bar=%.4g E=%s -> eps=%s (iters %d)"%(eta,s1['gamma'],s1['rho_bar'],np.round(s1['E'],3),np.round(s2['eps'],4),s2['iters']))
    out['eta=%g'%eta]={'gamma':s1['gamma'],'mu':s1['mu'],'lamQ':s1['lamQ'],'rho_bar':s1['rho_bar'],'E':s1['E'].tolist(),'eps':list(s2['eps']),'rho14':s2['rho14'],'l':s1['l'].tolist(),'Th0':s1['Th0'],'R0':s1['R0'],'zc':s1['zc'].tolist()}
json.dump(out,open(os.path.join(DATA,"theory3.json"),"w"),indent=1)
