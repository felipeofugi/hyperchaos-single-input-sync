"""Verificação simbólica da prova da Proposição 2 do artigo.

Pesos: x1, x2, x4 -> 1; x3 -> 2. W é um polinômio genérico de grau ponderado <= 4.
1) Decompõe Wdot = T6 + T5 + T4 + ... por grau ponderado.
2) Impõe T6 = 0 e T5 = 0 (condições necessárias mostradas no texto) e obtém a forma reduzida.
3) Restringe T4 + lambda*W4 aos eixos x1 e x2 (com x3 livre) e confere os coeficientes.
4) Confere a desigualdade final que leva à contradição.
"""
import itertools
import sympy as sp

x1, x2, x3, x4, L, lam = sp.symbols("x1 x2 x3 x4 L lambda", real=True)
a, b, c, h, m, n = sp.Integer(16), sp.Rational(1, 2), sp.Integer(10), sp.Integer(6), sp.Integer(18), sp.Integer(5)
k, r, be, d = sp.Rational(37, 10), sp.Integer(22), sp.Integer(-10), sp.Rational(13, 10)
f = [-a*x1 + b*x2*x3 - k*x2*x4,
     c*x2 - h*x1*x3 + r*x4,
     m*x2**2 - n*x3,
     -d*x4 + (h/b)*k*x1*x2 + be*x2]
X = [x1, x2, x3, x4]
wt = {x1: 1, x2: 1, x3: 2, x4: 1}

# W genérico de grau ponderado <= 4
mons, coefs = [], []
for i, j, l, p in itertools.product(range(5), range(5), range(3), range(5)):
    if i + j + p + 2*l <= 4:
        mons.append(x1**i * x2**j * x3**l * x4**p)
coefs = sp.symbols("w0:%d" % len(mons))
W = sum(cf*mo for cf, mo in zip(coefs, mons))
Wdot = sp.expand(sum(sp.diff(W, xi)*fi for xi, fi in zip(X, f)))

def parte(expr, w):
    """Parte de grau ponderado w de um polinômio."""
    e = sp.expand(expr.subs({x1: L*x1, x2: L*x2, x4: L*x4, x3: L**2*x3}, simultaneous=True))
    return sp.expand(e.coeff(L, w))

T6, T5 = parte(Wdot, 6), parte(Wdot, 5)
eqs = []
for T in (T6, T5):
    eqs += sp.Poly(T, *X).coeffs()
sol = sp.solve(eqs, coefs, dict=True)
assert len(sol) == 1
sol = sol[0]
Wr = sp.expand(W.subs(sol))
W4 = parte(Wr, 4)
rho = 12*x1**2 + x2**2
E = rho + x4**2
print("W4 reduzido =", sp.factor(W4))
# forma esperada: A*E^2 + x3*(D*rho + G*x4^2) + c3*x3^2
A, D, G, c3 = sp.symbols("A D G c3")
esperado = A*E**2 + x3*(D*rho + G*x4**2) + c3*x3**2
cand = sp.solve(sp.Poly(sp.expand(W4 - esperado), *X).coeffs(), [A, D, G, c3], dict=True)
print("W4 tem a forma A*E^2 + x3*(D*rho + G*x4^2) + c3*x3^2:", bool(cand), cand)

# T4 + lambda*W4 nos eixos
T4 = parte(sp.expand(sum(sp.diff(Wr, xi)*fi for xi, fi in zip(X, f))), 4)
P = sp.expand(T4 + lam*W4)
eixo1 = sp.expand(P.subs({x2: 0, x4: 0}))
eixo2 = sp.expand(P.subs({x1: 0, x4: 0}))
print("\neixo x1:", sp.collect(eixo1, [x1, x3]))
print("eixo x2:", sp.collect(eixo2, [x1, x3]))
livres = sorted(Wr.free_symbols - set(X), key=str)
print("coeficientes livres remanescentes de W:", livres)

# ---------------------------------------------------------------------------
# Passo final da prova (A = 1, D = -sigma1, c3 > 0, q12 livre)
s1, C3, q, lm = sp.symbols("sigma1 c3 q12 lambda_", real=True)
alpha1 = 144*(4*a - lm)                 # -(coef. de x1^4) no eixo x1
alpha2 = m*s1 - 4*c - lm                # -(coef. de x2^4) no eixo x2
delta = (2*n - lm)*C3                   # -(coef. de x3^2)
gam1 = (24*a + 12*n - 12*lm)*s1 - h*q   # coef. de x1^2 x3
gam2 = (n - 2*c - lm)*s1 + 2*m*C3 + b*q # coef. de x2^2 x3
# confere com o cálculo direto (w45 = 144, w38 = -12*sigma1, w8 = c3, w28 = q12)
print("\nconferência dos coeficientes nos eixos:")
e1 = eixo1.subs({sp.Symbol('w45'): 144, sp.Symbol('w38'): -12*s1, sp.Symbol('w8'): C3, sp.Symbol('w28'): q, lam: lm})
e2 = eixo2.subs({sp.Symbol('w45'): 144, sp.Symbol('w38'): -12*s1, sp.Symbol('w8'): C3, sp.Symbol('w28'): q, lam: lm})
print("  eixo x1:", sp.simplify(e1 - (-alpha1*x1**4 + gam1*x1**2*x3 - delta*x3**2)) == 0)
print("  eixo x2:", sp.simplify(e2 - (-alpha2*x2**4 + gam2*x2**2*x3 - delta*x3**2)) == 0)
comb = sp.expand(gam1 + 12*gam2)
print("  gamma1 + 12*gamma2 =", sp.factor(comb), "(q12 eliminado:", q not in comb.free_symbols, ")")
dif = sp.factor(sp.expand(432*(264 - 24*lm)*s1 - 2*(2*n - lm)*(alpha1 + 144*alpha2)))
print("  432(264-24λ)σ1 - 2(10-λ)(α1+144α2) =", dif)

# busca aleatória independente: nenhum (σ1, c3, q12, λ) deve satisfazer as duas condições
import random
random.seed(1)
achou = 0
for _ in range(200000):
    L_ = random.uniform(0, 10); S = random.uniform(-5, 60); Cc = 10**random.uniform(-3, 4); Q = random.uniform(-5000, 5000)
    A1 = 144*(64 - L_); A2 = 18*S - 40 - L_; Dl = (10 - L_)*Cc
    if A2 < 0:
        continue
    G1 = (444 - 12*L_)*S - 6*Q; G2 = (-15 - L_)*S + 36*Cc + 0.5*Q
    if G1 <= 2*(A1*Dl)**0.5 and G2 <= 2*(A2*Dl)**0.5:
        achou += 1
print("  pontos viáveis na busca aleatória (esperado 0):", achou)
