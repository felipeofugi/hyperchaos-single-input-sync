import numpy as np, json
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "absorbing")
P=json.load(open(os.path.join(DATA,"regions_best.json"))); sig,ss,a,lam,Es=P['sigma'],P['sstar'],P['a'],P['lam'],P['Estar']
y0=0.12; s3=np.sqrt(3); db=np.array([0.2,0.3,0.5,0.2])
def f(x,d):
    x1,x2,x3,x4=x
    return np.array([-16*x1+0.5*x2*x3-3.7*x2*x4, 10*x2-6*x1*x3+22*x4, 18*x2**2-5*x3, -1.3*x4+44.4*x1*x2-10*x2])+d
def parts(x):
    x1,x2,x3,x4=x; u=np.sqrt(12)*x1; E=u*u+x2*x2+x4*x4; Y=x3+a*E+y0
    VB=E-sig*x3; VA=E-(26*u*x2+24*u*x4)/(s3*Y); return VB,lam*VA
def grads(x,h=None):
    # analytic gradients
    x1,x2,x3,x4=x; u=np.sqrt(12)*x1; E=u*u+x2*x2+x4*x4; Y=x3+a*E+y0; G=26*u*x2+24*u*x4
    dE=np.array([24*x1,2*x2,0,2*x4])
    dG=np.array([np.sqrt(12)*(26*x2+24*x4),26*u,0,24*u])
    dY=np.array([0,0,1,0])+a*dE
    gB=dE-sig*np.array([0,0,1,0])
    gA=lam*(dE-(dG*Y-G*dY)/(s3*Y*Y))
    return gB,gA
if __name__=="__main__":
  rng=np.random.default_rng(1); worst=-np.inf; cnt={'B':0,'A':0,'tie':0}; n=400000
  for _ in range(n):
      E=Es*10**rng.uniform(0,1.5)
      v=rng.normal(size=3); v/=np.linalg.norm(v); u,x2,x4=np.sqrt(E)*v
      x3=rng.choice([rng.uniform(-0.11,0.2*ss*E), rng.uniform(0.5*ss*E,2*ss*E), rng.uniform(0,20*E)])
      x=np.array([u/np.sqrt(12),x2,x3,x4]); d=db*rng.choice([-1,1],size=4)*rng.uniform(0.5,1,size=4)
      VB,VA=parts(x); gB,gA=grads(x); fx=f(x,d)
      if abs(VB-VA)<1e-9*E: val=max(gB@fx,gA@fx); cnt['tie']+=1
      elif VB>VA: val=gB@fx; cnt['B']+=1
      else: val=gA@fx; cnt['A']+=1
      worst=max(worst,val/E)
  print("samples",n,cnt,"max(dV/dt)/E over samples =",worst)
