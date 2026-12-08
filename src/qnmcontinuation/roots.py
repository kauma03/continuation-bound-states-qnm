"""Muller's method for a zero of an analytic function."""
import cmath
import math

import mpmath as mp


def muller(F, s0, ds=1e-3, tol=1e-12, maxit=60):
    """Zero of F near s0. Returns (s, info) with info = converged, residual, iterations, step."""
    x0, x1, x2 = s0 - ds, s0 + ds, s0
    f0, f1, f2 = F(x0), F(x1), F(x2)
    it, step = 0, math.inf
    for it in range(1, maxit + 1):
        h1, h2 = x1 - x0, x2 - x1
        d1, d2 = (f1 - f0)/h1, (f2 - f1)/h2
        a = (d2 - d1)/(h2 + h1)
        b = a*h2 + d2
        c = f2
        disc = mp.sqrt(b*b - 4*a*c) if isinstance(c, mp.mpc) else cmath.sqrt(b*b - 4*a*c)
        den = b + disc if abs(b + disc) >= abs(b - disc) else b - disc
        if den == 0:
            break
        dx = -2*c/den
        x0, x1, x2 = x1, x2, x2 + dx
        f0, f1, f2 = f1, f2, F(x2)
        step = abs(dx)
        if step < tol*max(1.0, abs(x2)):
            break
    return x2, dict(converged=step < tol*max(1.0, abs(x2))*10, residual=abs(f2), iterations=it, step=float(step))
