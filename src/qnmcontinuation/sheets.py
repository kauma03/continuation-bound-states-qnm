"""Points of the frequency Riemann surface as lifted logarithms s = ln|ω| + iθ.

The outgoing solution has a logarithmic branch point at ω = 0. The physical sheet is the plane cut along the
negative imaginary axis, −π/2 < θ < 3π/2: QNMs have −π/2 < θ < 0, mirror QNMs π < θ < 3π/2, bound states
θ = π/2. Sheet m is θ shifted by 2πm.
"""
import cmath
import math


def arg_cut(w):
    t = cmath.phase(complex(w))
    return t + 2*math.pi if t <= -math.pi/2 else t


def lift(w, sheet=0):
    w = complex(w)
    return complex(math.log(abs(w)), arg_cut(w) + 2*math.pi*sheet)


def sheet_of(s):
    return math.floor((complex(s).imag + math.pi/2)/(2*math.pi))
