"""Leaver's continued fraction for V = f (g/r² + 2σ/r³), complex (g, σ), M = 1.

Recurrence in units 2M = 1 with ρ = −2iω and ℓ(ℓ+1) → g, 𝔰² → 1 − σ; tail a_{N+1}/a_N of Nollert. The principal
square root of the tail puts its cut on the negative imaginary ω axis: the fraction sees the physical sheet only.
"""
from .arith import FP


def cf(w, g, sigma, n=0, depth=2000, A=FP):
    """n-th inversion of the continued fraction, truncated at n + depth; zero at a mode."""
    rho = -2j*A.c(w)
    a = lambda k: (k + 1)*(k + 1 + 2*rho)
    b = lambda k: -(2*k*k + (8*rho + 2)*k + 8*rho*rho + 4*rho + g + sigma)
    c = lambda k: (k + 2*rho)**2 - (1 - sigma)
    N = n + depth
    c1 = A.sqrt(2*rho)
    if c1.real < 0:
        c1 = -c1
    t = -a(N)*(1 - c1/A.sqrt(N) - (A.c(0.75) - 2*rho)/N)
    for k in range(N, n, -1):
        t = a(k - 1)*c(k)/(b(k) - t)
    head = 0
    for k in range(n):
        head = a(k)*c(k + 1)/(b(k) - head)
    return b(n) - head - t
