"""Continuation of bound states to quasinormal modes of a Schwarzschild black hole in the couplings of the potential.

The radial equation  ψ'' + (ω² − f U) ψ = 0,  f = 1 − 2/r,  is solved for complex couplings (G = c = M = 1,
time dependence e^{−iωt}, ' = d/dx with x the tortoise coordinate). Frequencies are lifted logarithms
s = ln ω on the Riemann surface of the outgoing solution (see `sheets`).

Modules:
    arith      double precision (FP) and mpmath (MP) back-ends
    sheets     lifted log-frequency and sheet index
    radial     regularised Wronskian W(s) of the Regge–Wheeler family and of the Darboux family
    leaver     Leaver's continued fraction
    roots      Muller's method
    track      continuation of one zero along a path of couplings
    paths      the paths of the paper
    wells      bound states of the inverted wells
    branch     square-root branch points: bracketing, Newton, loop and square-root tests
    store      JSON storage under data/
    plotstyle  the style of the figures
"""
