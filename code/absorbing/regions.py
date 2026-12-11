"""Explicit region-split absorbing set for the disturbed master (S4).
u=sqrt(12)x1, E=u^2+x2^2+x4^2, Y=x3+aE, Omega=sqrt3*Y, G=26 u x2+24 u x4.
V_B=E-sigma*x3 ;  V_A=E-G/Omega ;  V=max(V_B, lam*V_A), lam=1-sigma*s*."""
import numpy as np, itertools, json
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "absorbing")
kap=np.sqrt(12)*3.7; mH3=18.0; mosc=30.692; mH2=212.96; mG=17.692; mEd=32.0
db=np.array([0.2,0.3,0.5,0.2]); D=np.sqrt(12*db[0]**2+db[1]**2+db[3]**2)
cnG=26*np.sqrt(12*db[0]**2+db[1]**2)+24*np.sqrt(12*db[0]**2+db[3]**2)
x3min=-0.11; y0=0.12; s3=np.sqrt(3)
cG=mG/s3                                 # |G/Omega| <= cG*E/Y
def c1(sig):
    Q=np.array([[-32,0,0],[0,20-18*sig,12],[0,12,-2.6]]); return -np.linalg.eigvalsh(Q).max()
def dVB(E,sig,shi):        # upper bound of dV_B/dt when x3 <= shi*E
    return -c1(sig)*E+5*sig*max(shi,0)*E+2*D*np.sqrt(E)+sig*db[2]
def dVA(E,slo,a):          # upper bound of dV_A/dt when x3 >= slo*E (slo>0)
    q=slo+a
    t=-2.6*E+mosc*(a+y0/E)/q*E
    t+=(mH2+kap*mH3*np.sqrt(E)+cnG/np.sqrt(E))/(s3*q)
    t+=cG*((18+32*a)/q**2+5/q+(db[2]+2*a*D*np.sqrt(E))/(q**2*E))
    t+=2*D*np.sqrt(E)
    return t
def analyse(sig,ss,a,Egrid=np.logspace(2,9,1400)):
    lam=1-sig*ss
    if lam<=0 or c1(sig)<=0: return None
    gmid=cG/(ss/2+a)*1.02          # |G/Omega| when x3 >= ss*E/2
    Ereq=2*lam*cG*1.02/(sig*a*ss)  # beyond this, V_A active => x3 >= ss*E/2
    ok=None
    for E in Egrid:
        if E<Ereq: ok=None; continue
        shi=ss+lam*gmid/(sig*E); slo=ss-lam*gmid/(sig*E)
        if slo<=0: ok=None; continue
        if dVB(E,sig,shi)<0 and dVA(E,slo,a)<0:
            if ok is None: ok=E
        else: ok=None
    if ok is None: return None
    Es=ok; gap=cG/a*1.02
    Vstar=max(Es+sig*abs(x3min), lam*(Es+gap))
    Eabs=Vstar/lam+gap
    return dict(sigma=sig,sstar=ss,a=a,lam=lam,c1=c1(sig),Estar=Es,Vstar=Vstar,Eabs=Eabs,
                M1=np.sqrt(Eabs/12),M2=np.sqrt(Eabs),M4=np.sqrt(Eabs),M3=(18*Eabs+db[2])/5)
best=None
for sig in [6,7,8,9,10]:
    for ss in np.linspace(0.002,0.06,59):
        for a in np.geomspace(1e-5,1e-3,25):
            r=analyse(sig,ss,a)
            if r and (best is None or r['Eabs']<best['Eabs']): best=r
# constants of Appendix A (Steps 4-5) at the selected parameters
sig,ss,a,lam,Es=best['sigma'],best['sstar'],best['a'],best['lam'],best['Estar']
gmid=cG/(ss/2+a)*1.02; Ereq=2*lam*cG*1.02/(sig*a*ss)
shi=ss+lam*gmid/(sig*Es); slo=ss-lam*gmid/(sig*Es)
bB=dVB(Es,sig,shi)/Es; bA=dVA(Es,slo,a)/Es          # the two bounds divided by E at E = E*
best.update(eps0=-max(bB,bA),Ereq=Ereq,gmid=gmid,gap=cG/a*1.02,D=D,cnG=cnG,boundB_over_E=bB,boundA_over_E=bA)
print({k:(float('%.5g'%v)) for k,v in best.items()})
json.dump({k:float(v) for k,v in best.items()},open(os.path.join(DATA,"regions_best.json"),"w"),indent=1)
