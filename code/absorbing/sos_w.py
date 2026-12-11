"""Weighted-degree SOS search (x3 has weight 2) for an absorbing function W of the disturbed master.
Region x3 >= x3min (absorbing by Lemma 1, independent of any bound on x2) is imposed by S-procedure.
Conditions (all SOS):
 (P1) W - eps*|xi|^2 - s0*(xi3 - xi3min)
 (P2) -grad W.f - lam W + mu - sum_i dbar_i t_i - s1*(xi3 - xi3min)
 (P3) t_i -/+ d_i W - s_{i,+/-}*(xi3 - xi3min)
"""
import numpy as np, cvxpy as cp, sympy as sp, itertools, os, sys, pickle, time
WT=(1,1,2,1)
def wmons(D):
    out=[]
    for e in itertools.product(*[range(D//w+1) for w in WT]):
        if sum(a*w for a,w in zip(e,WT))<=D: out.append(tuple(e))
    out.sort(key=lambda e:(sum(a*w for a,w in zip(e,WT)),e)); return out
class WB:
    def __init__(self,D): self.m=wmons(D); self.idx={e:i for i,e in enumerate(self.m)}
    def __len__(self): return len(self.m)
D=int(os.environ.get("SOS_D","6")); S3=float(os.environ.get("SOS_S3","200"))
a,b,c,h,m,n=16,sp.Rational(1,2),10,6,18,5; k,r,be,d=sp.Rational(37,10),22,-10,sp.Rational(13,10); g=h/b*k
S=[20/sp.sqrt(12),sp.Integer(20),sp.nsimplify(S3),sp.Integer(20)]
xi=sp.symbols('xi1:5'); x=[S[i]*xi[i] for i in range(4)]
f=[-a*x[0]+b*x[1]*x[2]-k*x[1]*x[3], c*x[1]-h*x[0]*x[2]+r*x[3], m*x[1]**2-n*x[2], -d*x[3]+g*x[0]*x[1]+be*x[1]]
fh=[sp.expand(f[i]/S[i]) for i in range(4)]
dbm=[0.2,0.3,0.5,0.2]; dbar=np.array([float(dbm[i]/S[i]) for i in range(4)])
xi3min=float(-sp.Rational(1,2)/n/S[2])*1.05                     # x3 >= -dbar3/n (Lemma 1), with 5% slack
BW=WB(D); BT=WB(D+2); BG=WB(D//2); BS=WB(D//2-1)
def mono(e): return sp.Mul(*[xi[i]**e[i] for i in range(4)])
def vec(expr,B):
    v=np.zeros(len(B)); P=sp.Poly(sp.expand(expr),*xi)
    for mm,cc in P.terms():
        mm=tuple(int(t) for t in mm); v[B.idx[mm]]+=float(cc)
    return v
t0=time.time()
Wdot=np.array([vec(sum(sp.diff(mono(e),xi[i])*fh[i] for i in range(4)),BT) for e in BW.m]).T
dW=[np.array([vec(sp.diff(mono(e),xi[i]),BW) for e in BW.m]).T for i in range(4)]
def emb(Bi,Bo):
    T=np.zeros((len(Bo),len(Bi)))
    for j,e in enumerate(Bi.m): T[Bo.idx[e],j]=1
    return T
EWT=emb(BW,BT)
def gram(Gv,Bz,Bo):
    rows={}
    for i,ea in enumerate(Bz.m):
        for j,eb in enumerate(Bz.m):
            e=tuple(p+q for p,q in zip(ea,eb)); rows.setdefault(Bo.idx[e],[]).append((i,j))
    A=np.zeros((len(Bo),len(Bz)*len(Bz)))
    for o,lst in rows.items():
        for i,j in lst: A[o,i*len(Bz)+j]+=1
    return A@cp.vec(Gv,order='C')
def mult_region(Gv,Bz,Bo):   # coefficients of s(xi)*(xi3-xi3min), s = z'Gz
    A=np.zeros((len(Bo),len(Bz)*len(Bz)))
    for i,ea in enumerate(Bz.m):
        for j,eb in enumerate(Bz.m):
            e=tuple(p+q for p,q in zip(ea,eb))
            e3=list(e); e3[2]+=1
            A[Bo.idx[tuple(e3)],i*len(Bz)+j]+=1; A[Bo.idx[e],i*len(Bz)+j]+=-xi3min
    return A@cp.vec(Gv,order='C')
print("bases: W %d, test %d, Gram %d, mult %d  (build %.1fs)"%(len(BW),len(BT),len(BG),len(BS),time.time()-t0))
def solve(lam,eps=1e-2,solver=os.environ.get("SOS_SOLVER","CLARABEL"),verbose=False):
    w=cp.Variable(len(BW)); mu=cp.Variable(); t=[cp.Variable(len(BW)) for _ in range(4)]
    PSD=lambda B: cp.Variable((len(B),len(B)),PSD=True)
    one=np.zeros(len(BW)); one[BW.idx[(0,0,0,0)]]=1
    quad=sum(np.eye(len(BW))[BW.idx[tuple(2 if j==i else 0 for j in range(4))]] for i in range(4))
    cons=[]
    G0,S0=PSD(BG),PSD(BS); cons.append(w-eps*quad==gram(G0,BG,BW)+mult_region(S0,BS,BW))
    G1,S1=PSD(BG),PSD(BS)
    p2=-(Wdot@w)-lam*(EWT@w)+mu*(EWT@one)-sum(dbar[i]*(EWT@t[i]) for i in range(4))
    cons.append(p2==EWT@(gram(G1,BG,BW)+mult_region(S1,BS,BW)))
    for i in range(4):
        for sgn in (+1,-1):
            Gi,Si=PSD(BG),PSD(BS); cons.append(t[i]-sgn*(dW[i]@w)==gram(Gi,BG,BW)+mult_region(Si,BS,BW))
    prob=cp.Problem(cp.Minimize(mu),cons)
    kw={"eps":1e-9,"max_iters":200000} if solver=="SCS" else {}
    t1=time.time()
    try: prob.solve(solver=solver,verbose=verbose,**kw)
    except Exception as ex: return dict(status="error: "+str(ex)[:80],time=time.time()-t1)
    out=dict(status=prob.status,time=time.time()-t1)
    if prob.status in ("optimal","optimal_inaccurate"):
        out.update(lam=lam,mu=float(mu.value),R=float(mu.value)/lam,w=w.value,t=[ti.value for ti in t],eps=eps)
    return out
if __name__=="__main__":
    res={}
    for lam in [float(v) for v in sys.argv[1:]] or [0.1,0.5,1.0]:
        s=solve(lam)
        print("D=%d lam=%g -> %s (%.1fs)"%(D,lam,s['status'],s['time']), "" if 'mu' not in s else "mu=%.6g R=%.6g"%(s['mu'],s['R']),flush=True)
        if 'mu' in s: res[lam]=s
    pickle.dump(res,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","data","absorbing","sosw_D%d.pkl"%D),"wb"))

def solve_margin(lam,mu0,eps=1e-3,solver=os.environ.get("SOS_SOLVER","CLARABEL"),verbose=False):
    """normalize trace(G0)=1, fix mu=mu0, maximize tau with G1 >= tau*I and multiplier Grams >= 0."""
    w=cp.Variable(len(BW)); t=[cp.Variable(len(BW)) for _ in range(4)]; tau=cp.Variable()
    PSD=lambda B: cp.Variable((len(B),len(B)),PSD=True)
    one=np.zeros(len(BW)); one[BW.idx[(0,0,0,0)]]=1
    quad=sum(np.eye(len(BW))[BW.idx[tuple(2 if j==i else 0 for j in range(4))]] for i in range(4))
    cons=[]
    G0,S0=PSD(BG),PSD(BS); cons+= [w-eps*quad==gram(G0,BG,BW)+mult_region(S0,BS,BW), cp.trace(G0)==1]
    G1=cp.Variable((len(BG),len(BG)),symmetric=True); S1=PSD(BS)
    cons.append(G1-tau*np.eye(len(BG))>>0)
    p2=-(Wdot@w)-lam*(EWT@w)+mu0*(EWT@one)-sum(dbar[i]*(EWT@t[i]) for i in range(4))
    cons.append(p2==EWT@(gram(G1,BG,BW)+mult_region(S1,BS,BW)))
    for i in range(4):
        for sgn in (+1,-1):
            Gi,Si=PSD(BG),PSD(BS); cons.append(t[i]-sgn*(dW[i]@w)==gram(Gi,BG,BW)+mult_region(Si,BS,BW))
    cons.append(tau<=1)
    prob=cp.Problem(cp.Maximize(tau),cons)
    t1=time.time()
    try: prob.solve(solver=solver,verbose=verbose)
    except Exception as ex: return dict(status="error: "+str(ex)[:60],time=time.time()-t1)
    out=dict(status=prob.status,time=time.time()-t1)
    if prob.status in ("optimal","optimal_inaccurate"): out.update(tau=float(tau.value),w=w.value)
    return out
