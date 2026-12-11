# certify max_{|v|=1} |24u^2x2-26x2^2x4-24x2x4^2| <= 18 :  18^2 (u^2+x2^2+x4^2)^3 - p^2 is SOS (Gram on cubic monomials)
import numpy as np, cvxpy as cp, sympy as sp, itertools
u,x2,x4=sp.symbols('u x2 x4'); X=(u,x2,x4)
p=24*u**2*x2-26*x2**2*x4-24*x2*x4**2
target=sp.Poly(sp.expand(18**2*(u**2+x2**2+x4**2)**3-p**2),*X)
mons=[m for m in itertools.product(range(4),repeat=3) if sum(m)==3]
G=cp.Variable((len(mons),len(mons)),PSD=True); tau=cp.Variable()
coef={}
for i,a in enumerate(mons):
    for j,b in enumerate(mons):
        e=tuple(x+y for x,y in zip(a,b)); coef.setdefault(e,[]).append((i,j))
tc={tuple(int(t) for t in m):float(c) for m,c in target.terms()}
cons=[cp.sum(cp.hstack([G[i,j] for i,j in lst]))==tc.get(e,0.0) for e,lst in coef.items()]
cons.append(G-tau*np.eye(len(mons))>>0)
cp.Problem(cp.Maximize(tau),cons).solve(solver="CLARABEL")
print("min eig margin tau* =",tau.value,"(>0 => certificate robust to rounding)")
