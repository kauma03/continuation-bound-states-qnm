"""Mirror QNMs of the gravitational perturbations, ℓ = 2–5, the start points of the backward paths.

Zeros of W at the physical point found from a grid of seeds in the third quadrant, sorted by damping, and each
checked against Leaver's continued fraction. For ℓ = 2 the index 8 belongs to the special frequency −2i, which
is not a QNM: the list skips it.

    python scripts/qnms.py            → data/qnms.json
"""
import cmath
import math

from qnmcontinuation import leaver, radial, store
from qnmcontinuation.paths import SIGMA0, g0
from qnmcontinuation.roots import muller

NMAX = {2: 11, 3: 12, 4: 15, 5: 18}


def mirror_qnms(ell):
    m = radial.rw(g0(ell), SIGMA0)
    wr0 = (ell + 0.5)/math.sqrt(27)          # eikonal Re ω of the fundamental, to place the seeds
    found = []
    for im in [-0.05 - 0.05*k for k in range(108)]:
        for re in (-0.4*wr0, -0.7*wr0, -1.0*wr0, -1.2*wr0):
            w0 = complex(re, im)
            s, info = muller(m.W, complex(math.log(abs(w0)), cmath.phase(w0) % (2*math.pi)))
            s = complex(s)
            if info["converged"] and math.pi < s.imag < 1.5*math.pi - 1e-3 and -cmath.exp(s).imag < 5.4 \
                    and all(abs(s - q) > 1e-6 for q in found):
                found.append(s)
    found.sort(key=lambda q: -cmath.exp(q).imag)
    labels = [n for n in range(len(found) + 1) if not (ell == 2 and n == 8)]
    rows = []
    for n, s in zip(labels, found):
        if n > NMAX[ell]:
            break
        sL, _ = muller(lambda q: leaver.cf(cmath.exp(q), g0(ell), SIGMA0, n=n, depth=8000), s)
        w, wL = cmath.exp(s), cmath.exp(complex(sL))
        rows.append(dict(n=n, s=store.cj(s), omega=store.cj(w), leaver=store.cj(wL), diff=abs(w - wL)))
        print(f"ℓ={ell} n={n:2d} ω = {w:.10f}  |W − Leaver| = {abs(w - wL):.1e}", flush=True)
    return rows


if __name__ == "__main__":
    store.save({str(ell): mirror_qnms(ell) for ell in (2, 3, 4, 5)}, "qnms.json")
