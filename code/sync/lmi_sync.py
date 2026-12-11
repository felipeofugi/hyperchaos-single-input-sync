"""Polytopic LMI for the underactuated synchronization gain (system S4, control on x2).
V = 1/2 e'P e with the structure forced by exact cubic cancellation:
   P11 = 12 P44, P22 = P44 + 7.4 P34 (=1), P12=P13=P14=P23=P24=0, free: P33, P34.
Quadratic part of dV/dt is e' sym(P (A + Dq(x) - k1 B B')) e, affine in master state x
-> imposing  M(x_v) <= -alpha P  at the 16 vertices of the box Omega_M is exact for the box."""
import numpy as np, cvxpy as cp, itertools, json, sys
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sync")
a,b,c,h,m,n=16,0.5,10,6,18,5; k,r,be,d=3.7,22,-10,1.3; g=h/b*k
A=np.array([[-a,0,0,0],[0,c,0,r],[0,0,-n,0],[0,be,0,-d]],float)
def Dq(x):
    x1,x2,x3,x4=x
    return np.array([[0,b*x3-k*x4,b*x2,-k*x2],[-h*x3,0,-h*x1,0],[0,2*m*x2,0,0],[g*x2,g*x1,0,0]],float)
E=lambda i,j:(lambda Z:(Z.__setitem__((i,j),1.0),Z)[1])(np.zeros((4,4)))
def build_P(p33,p34,diag_only=False):
    p44=1-7.4*p34
    P=12*p44*E(0,0)+E(1,1)+p33*E(2,2)+p44*E(3,3)+p34*(E(2,3)+E(3,2))
    return P
def solve(box,alpha,theta=0.25,diag_only=False,solver="CLARABEL",verbose=False):
    p33=cp.Variable(); p34=cp.Variable() if not diag_only else 0.0; k1=cp.Variable()
    p44=1-7.4*p34
    P=build_P(p33,p34)
    cons=[p33>=1e-3, p44>=1e-3, P>>1e-6*np.eye(4)]
    B2=E(1,1)
    for v in itertools.product(*box):
        Mv=P@(A+Dq(v))
        Mv=0.5*(Mv+Mv.T)-k1*B2
        # Young reserve for allowed cubic terms 18 P33 e2^2 e3 and 18 P34 e2^2 e4
        Mv=Mv+theta*n*p33*E(2,2)+theta*d*p44*E(3,3)
        cons.append(Mv+alpha*P<<0)
    prob=cp.Problem(cp.Minimize(k1),cons)
    try: prob.solve(solver=solver,verbose=verbose)
    except Exception as ex: return None
    if prob.status not in ("optimal","optimal_inaccurate"): return None
    pv34=0.0 if diag_only else float(p34.value)
    return dict(k1=float(k1.value),p33=float(p33.value),p34=pv34,p44=1-7.4*pv34,status=prob.status)
if __name__=="__main__":
    boxes={
     "caixa do relatorio (|x1|<=3.5,|x2|<=20,|x4|<=26, x3 in [0,272])":[(-3.5,3.5),(-20,20),(0,272),(-26,26)],
     "caixa com x4>=0":[(-3.5,3.5),(-20,20),(0,272),(0,26)],
     "caixa observada sem margem":[(-2.37,2.93),(-15.75,17.33),(40.9,236.1),(4.02,22.81)],
    }
    out={}
    for name,box in boxes.items():
        for diag in (True,False):
            for alpha in (0.25,0.5,1.0,1.25):
                s=solve(box,alpha,diag_only=diag)
                key=f"{name} | {'P diagonal' if diag else 'P com P34'} | alpha={alpha}"
                out[key]=s
                print(key, "->", None if s is None else "k1=%.4g p33=%.4g p34=%.3g"%(s['k1'],s['p33'],s['p34']))
    json.dump(out,open(os.path.join(DATA,"lmi_results.json"),"w"),indent=1)
