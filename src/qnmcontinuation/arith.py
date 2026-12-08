"""Arithmetic back-ends: the same algorithms run in double precision (FP) or in mpmath (MP(dps))."""
import cmath

import mpmath as mpm
from scipy import special


class FP:
    name = "fp"
    eps = 2.2e-16
    dps = 15
    pi = cmath.pi
    exp = staticmethod(cmath.exp)
    log = staticmethod(cmath.log)
    sqrt = staticmethod(cmath.sqrt)

    @staticmethod
    def c(z):
        return complex(z)

    @staticmethod
    def rgamma(z):
        return complex(special.rgamma(complex(z)))


class MP:
    """mpmath at `dps` decimal digits; creating one sets the global mp.dps."""
    name = "mp"

    def __init__(self, dps=30):
        self.dps = dps
        self.eps = mpm.mpf(10)**(-dps)
        self.pi = mpm.pi
        self.exp, self.log, self.sqrt = mpm.exp, mpm.log, mpm.sqrt
        self.rgamma = mpm.rgamma
        mpm.mp.dps = dps

    def c(self, z):
        return mpm.mpc(z)
