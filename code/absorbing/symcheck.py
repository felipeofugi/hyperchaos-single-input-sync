import sympy as sp
u,x2,x3,x4,a,y0=sp.symbols('u x2 x3 x4 a y0',real=True); d1,d2,d3,d4=sp.symbols('d1:5',real=True)
k=sp.sqrt(12)*sp.Rational(37,10); s3=sp.sqrt(3)
# dynamics in (u,x2,x3,x4) from the original system (x1=u/sqrt12)
x1=u/sp.sqrt(12)
f1=-16*x1+sp.Rational(1,2)*x2*x3-sp.Rational(37,10)*x2*x4+d1
f2=10*x2-6*x1*x3+22*x4+d2
f3=18*x2**2-5*x3+d3
f4=-sp.Rational(13,10)*x4+12*sp.Rational(37,10)*x1*x2-10*x2+d4
fu=sp.sqrt(12)*f1
E=u**2+x2**2+x4**2; Y=x3+a*E+y0; Om=s3*Y; om=s3*x3; G=26*u*x2+24*u*x4
grad=lambda F:(sp.diff(F,u)*fu+sp.diff(F,x2)*f2+sp.diff(F,x3)*f3+sp.diff(F,x4)*f4)
VA=E-G/Om
Edot=grad(E)
Osc=26*(x2**2-u**2)+24*x2*x4
H0=-396*u*x2+sp.Rational(784,5)*u*x4+k*(24*u**2*x2-26*x2**2*x4-24*x2*x4**2)
nE=2*(sp.sqrt(12)*u*d1+x2*d2+x4*d4)
nG=26*(sp.sqrt(12)*d1*x2+u*d2)+24*(sp.sqrt(12)*d1*x4+u*d4)
Omdot=s3*(f3+a*Edot)
claimed=-6*(u**2+x2**2)-sp.Rational(13,5)*x4**2+(1-om/Om)*Osc-H0/Om+G*Omdot/Om**2+nE-nG/Om
print("dV_A identity:",sp.simplify(sp.expand(sp.together(grad(VA)-claimed)))==0)
sig=sp.symbols('sigma')
VB=E-sig*x3
claimedB=-32*u**2+(20-18*sig)*x2**2-sp.Rational(13,5)*x4**2+24*x2*x4+5*sig*x3+nE-sig*d3
print("dV_B identity:",sp.simplify(sp.expand(grad(VB)-claimedB))==0)
print("kappa check:",sp.nsimplify(k**2), " 44.4/sqrt12 == kappa:",sp.simplify(sp.Rational(444,10)/sp.sqrt(12)-k)==0)
