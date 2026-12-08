"""Regularised Wronskian of  ψ'' + (ω² − f U) ψ = 0,  U = N(r)/(r³ E(r)),  N, E polynomials,  M = 1.

Multiplied by r²(r − 2)² E, the equation in r has polynomial coefficients

    a2 ψ_rr + a1 ψ_r + a0 ψ = 0,   a2 = r²(r − 2)² E,   a1 = 2r(r − 2) E,   a0 = ω² r⁴ E − (r − 2) N,

with regular singular points r = 0, 2 and the roots of E, and an irregular one at infinity.

Horizon:  ψ_H = y^{−2iω} Σ c_k y^k,  y = r − 2.  With c_k = Γ(1 − 4iω) b_k / Γ(k + 1 − 4iω) the b_k are
          polynomials in ω and the couplings, and ψ_H / Γ(1 − 4iω) is entire in them.
Infinity: ψ_∞ = exp(iωr + 2iω ln(r/2)) Σ a_k r^{−k}, summed to its smallest term at a far point of argument
          π/2 − θ, θ = Im s, and carried to the matching point by Taylor steps; one more sheet is one more
          turn of this path around r = 0, 2.
W(s) = f (ψ_H,reg ∂_r ψ_∞ − ∂_r ψ_H,reg ψ_∞) at r = 3, entire in s and in the couplings.
"""
import math

from .arith import FP


def padd(p, q):
    n = max(len(p), len(q))
    return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]


def pmul(p, q):
    out = [0]*(len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a*b
    return out


def pscale(p, c):
    return [c*a for a in p]


def pshift(p, c):
    """Coefficients of p(c + h) in h."""
    out = [0]*len(p)
    for a in reversed(p):
        new = [0]*len(p)
        for i, b in enumerate(out):
            new[i] += b*c
            if i + 1 < len(p):
                new[i + 1] += b
        new[0] += a
        out = new
    return out


def prev(p):
    """r^deg p(1/r) as a polynomial in t = 1/r."""
    while len(p) > 1 and p[-1] == 0:
        p = p[:-1]
    return list(reversed(p))


def smul(a, b, K):
    out = [0]*K
    for i in range(min(K, len(a))):
        if a[i] == 0:
            continue
        for j in range(min(K - i, len(b))):
            out[i + j] += a[i]*b[j]
    return out


def sdiv(a, b, K):
    a = list(a) + [0]*max(0, K - len(a))
    out = [0]*K
    for n in range(K):
        v = a[n] - sum(out[k]*b[n - k] for k in range(max(0, n - len(b) + 1), n))
        out[n] = v/b[0]
    return out


class Radial:
    """The equation for given N, E; `A` is the arithmetic back-end, (g, σ) set the far radius."""

    def __init__(self, N, E, A=FP, g=None, sigma=None, extra_sing=()):
        self.A = A
        self.N = [A.c(v) for v in N]
        self.E = [A.c(v) for v in E]
        self.g, self.sigma = g, sigma
        self.sing = [A.c(0), A.c(2)] + [A.c(z) for z in extra_sing]

    def coeffs(self, w):
        A = self.A
        rm2 = [A.c(-2), 1]
        a2 = pmul(pmul([0, 0, 1], pmul(rm2, rm2)), self.E)
        a1 = pscale(pmul(pmul([0, 1], rm2), self.E), 2)
        a0 = padd(pscale(pmul([0, 0, 0, 0, 1], self.E), w*w), pscale(pmul(rm2, self.N), -1))
        return a2, a1, a0

    def _dist(self, r):
        return min(abs(r - z) for z in self.sing)

    def step(self, coeffs, r, psi, dpsi, h, w):
        """(ψ, ψ_r) from r to r + h by a Taylor series."""
        A = self.A
        a2, a1, a0 = (pshift(p, r) for p in coeffs)
        hp = [A.c(1)]
        for _ in range(max(len(a2), len(a1), len(a0))):
            hp.append(hp[-1]*h)
        b2 = [c*hp[j] for j, c in enumerate(a2)]
        b1 = [h*c*hp[j] for j, c in enumerate(a1)]
        b0 = [h*h*c*hp[j] for j, c in enumerate(a0)]
        C = [psi, h*dpsi]
        val, der = C[0] + C[1], C[1]
        scale = abs(psi) + abs(h*dpsi)
        small, kmax = 0, int(4*A.dps) + 80
        for n in range(kmax):
            acc = 0
            for j in range(1, len(b2)):
                if n - j + 2 >= 0:
                    acc += b2[j]*(n - j + 2)*(n - j + 1)*C[n - j + 2]
            for j in range(len(b1)):
                if n - j + 1 >= 0:
                    acc += b1[j]*(n - j + 1)*C[n - j + 1]
            for j in range(len(b0)):
                if n - j >= 0:
                    acc += b0[j]*C[n - j]
            c = -acc/(b2[0]*(n + 2)*(n + 1))
            C.append(c)
            val += c
            der += (n + 2)*c
            scale = max(scale, abs(val))
            small = small + 1 if abs(c)*(n + 2) < A.eps*scale else 0
            if small >= 3:
                break
        else:
            raise RuntimeError("Taylor step did not converge")
        return val, der/h

    def continue_along(self, w, pts, psi, dpsi):
        """Carry (ψ, ψ_r) along the polygon pts, steps ≤ a third of the distance to a singular point and ≤ 3/|ω|."""
        coeffs = self.coeffs(w)
        r = pts[0]
        for target in pts[1:]:
            while abs(target - r) > 0:
                hmax = min(self._dist(r)/3, 3/abs(w))
                d = target - r
                h = d if abs(d) <= hmax else d/abs(d)*hmax
                psi, dpsi = self.step(coeffs, r, psi, dpsi, h, w)
                r = target if h is d else r + h
        return psi, dpsi

    def horizon(self, w, y):
        """(ψ_H,reg, ∂_r ψ_H,reg) at r = 2 + y."""
        A = self.A
        rho = -2j*w
        Es = pshift(self.E, A.c(2))
        two_y = [A.c(2), A.c(1)]
        al = pmul(pmul(two_y, two_y), Es)
        be = pscale(pmul(two_y, Es), 2)
        ga = padd(pscale(pmul(pmul(pmul(two_y, two_y), pmul(two_y, two_y)), Es), w*w),
                  pscale(pmul([0, 1], pshift(self.N, A.c(2))), -1))
        J = max(len(al), len(be), len(ga)) - 1
        get = lambda p, j: p[j] if j < len(p) else 0
        b = [A.c(1)]
        d0 = A.rgamma(1 + 2*rho)
        val, der = d0, rho*d0/y
        yk = A.c(1)
        scale, small = abs(val), 0
        for n in range(1, int(5*A.dps) + 200):
            acc, poch = 0, A.c(1)
            for j in range(1, min(J, n) + 1):
                if j > 1:
                    poch *= (n - j + 1 + 2*rho)
                m = n - j + rho
                acc += (get(al, j)*m*(m - 1) + get(be, j)*m + get(ga, j))*poch*b[n - j]
            b.append(-acc/(al[0]*n))
            yk *= y
            dn = b[n]*A.rgamma(n + 1 + 2*rho)*yk
            val += dn
            der += (n + rho)*dn/y
            scale = max(scale, abs(val))
            small = small + 1 if abs(dn)*(n + 1) < A.eps*scale else 0
            if small >= 3:
                break
        else:
            raise RuntimeError("horizon series did not converge")
        ypow = A.exp(rho*A.log(y))
        return ypow*val, ypow*der

    def asymptotic_coeffs(self, w, rf):
        A = self.A
        K = int(2*abs(w*rf)) + 30
        one = A.c(1)
        inv12 = sdiv([one], [one, A.c(-2)], K)
        Sp = [1j*w, 2j*w]
        P = smul([0, 0, 2], inv12, K)
        Nr, Er = prev(self.N), prev(self.E)
        shift = 3 + (len(Er) - 1) - (len(Nr) - 1)
        Ut = [0]*shift + sdiv(Nr, Er, K)
        Q = padd(pscale(smul(inv12, inv12, K), w*w), pscale(smul(Ut, inv12, K), -1))
        B = padd(padd([0, 0, -2j*w], smul(Sp, Sp, K)), padd(smul(P, Sp, K), Q))[:K]
        Bt = B[2:] + [0, 0]
        Aa = padd([2*x for x in Sp], P)[:K]
        a = [one]
        for k in range(K - 1):
            acc = k*(k + 1)*a[k]
            for j in range(1, k + 1):
                acc -= Aa[j]*(k - j + 1)*a[k - j + 1]
            for j in range(k + 1):
                acc += Bt[j]*a[k - j]
            a.append(acc/(Aa[0]*(k + 1)))
        return a

    def infinity(self, w, rf, logr):
        """(ψ_∞, ∂_r ψ_∞) at r = rf with ln r = logr, the series cut at its smallest term."""
        A = self.A
        one = A.c(1)
        a = self.asymptotic_coeffs(w, rf)
        t = 1/rf
        s0, st0, tk = one, 0, one
        h, ht, err = s0, st0, abs(one)
        for k in range(1, len(a)):
            tk *= t
            term = a[k]*tk
            s0 += term
            st0 += k*a[k]*tk/t
            if abs(term) < err:
                h, ht, err = s0, st0, abs(term)
            if err < A.eps*abs(h):
                break
        pref = A.exp(1j*w*rf + 2j*w*(logr - A.log(2)))
        return pref*h, pref*((1j*w + 2j*w*t)*h - t*t*ht), err

    def _arc_radius(self, w):
        """Radius in [3, 9] of the arc to the matching point; keeps the growth of round-off below e³."""
        L = 1.5/max(-float(w.imag), 1e-9)
        if 6 + 2*math.log(7) <= L:
            return 9.0
        lo, hi = 3.0, 9.0
        for _ in range(30):
            R = (lo + hi)/2
            if R - 3 + 2*math.log(R - 2) > L:
                hi = R
            else:
                lo = R
        return lo

    def _far_radius(self, w, digits, R_arc):
        # far enough for the asymptotic series to reach the working precision, and past the turning point of the
        # centrifugal tail
        size = abs(complex(self.g)) + abs(complex(self.sigma if self.sigma is not None else 0))
        return max(float(max(digits/2 + 8, digits/2 + 2.5*math.sqrt(size))/abs(w)), 1.5*R_arc)

    def W(self, s):
        """Regularised Wronskian at the lifted log-frequency s."""
        A = self.A
        s = A.c(s)
        w = A.exp(s)
        ym = A.c(min(1.0, min(abs(z - 2) for z in self.sing if abs(z - 2) > 0)/2))
        R_arc = self._arc_radius(w)
        phi = A.pi/2 - s.imag
        Rf = self._far_radius(w, A.dps*math.log(10), R_arc)
        rf = Rf*A.exp(1j*phi)
        psi, dpsi, _ = self.infinity(w, rf, A.log(Rf) + 1j*phi)
        nseg = max(1, int(abs(float(phi))/(math.pi/8)) + 1)
        arc = [R_arc*A.exp(1j*phi*(1 - k/nseg)) for k in range(nseg + 1)]
        psi, dpsi = self.continue_along(w, [rf] + arc + [2 + ym], psi, dpsi)
        hH, dH = self.horizon(w, ym)
        return ym/(2 + ym)*(hH*dpsi - dH*psi)


def rw(g, sigma, A=FP):
    """Regge–Wheeler family V = f (g/r² + 2σ/r³); physical point (ℓ(ℓ+1), 1 − 𝔰²)."""
    return Radial([2*A.c(sigma), A.c(g)], [1], A, g, sigma)


def darboux(mu, beta, family="rw", ell=2, A=FP):
    """The pair V_RW,Z(μ, β) = μ(U² − u₀²) ∓ βU', U = u₀ + 3f/(r(νr + 3)), ν = (ℓ − 1)(ℓ + 2)/2, u₀ = ν(ν + 1)/3.

    (μ, β) = (1, 1) is the physical pair, (−1, −1) the inverted wells; V_Z(μ, β) = V_RW(μ, −β).
    """
    nu = (ell - 1)*(ell + 2)/2
    mu, beta, nu = A.c(mu), A.c(beta), A.c(nu)
    if family == "z":
        beta = -beta
    NA = [A.c(-18), A.c(9), 6*nu**2 + 6*nu, 2*nu**3 + 2*nu**2]
    NB = [A.c(36), 18*nu - 9, -6*nu, A.c(0)]
    N = [mu*a - beta*b for a, b in zip(NA, NB)]
    E = [A.c(9), 6*nu, nu**2]
    # μ(2ν + 2) is the coefficient of f/r² at large r: the solver needs it only to place its far point
    return Radial(N, E, A, mu*(2*nu + 2), None, [-3/nu])
