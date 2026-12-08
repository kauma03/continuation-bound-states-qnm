"""Continuation of one zero of W along a path t ∈ [0, 1] of couplings.

`model_at(t, A)` returns the equation at t with arithmetic A. Predictor: secant in t. Corrector: Muller from the
prediction and from the previous zero; a step is accepted only if both land on the same zero within `dmax` of the
previous one, otherwise it is halved. Status: done, stall (step below hmin), escape_infinity, to_branch_point,
timeout. Sheet changes, and arrivals on a fixed frequency ω = −ik/4, are logged as events.
"""
import cmath
import math
import time

from .arith import FP, MP
from .roots import muller
from .sheets import sheet_of

# The jump guard: with dmax = 0.15 a zero can jump to a neighbouring level in deep wells, where the levels
# are closer than that in s; 0.03 with steps of at most 0.01 in t is safe on every path of the paper.
DEFAULT = dict(dmax=0.03, hmax=0.01)


def track(model_at, s0, A=FP, h0=0.02, hmin=1e-7, hmax=0.05, tol=1e-12, dmax=0.15, wmax=60.0, wmin=1e-9,
          tmax=55.0, fp_tol=1e-8):
    t0 = time.time()
    F = lambda t: model_at(t, A).W
    s, info = muller(F(0.0), complex(s0), tol=tol)
    s = complex(s)
    pts = [dict(t=0.0, s=[s.real, s.imag])]
    events, status = [], "done"

    def fixed_pole(s_):
        w_ = cmath.exp(s_)
        k = round((4j*w_).real)
        return k if k >= 1 and abs(w_ + 0.25j*k) < fp_tol*(1 + abs(w_)) else None

    def stalled():
        events.append(dict(kind="stall", t=t, s=[s.real, s.imag]))
        return "stall"

    t, h, v = 0.0, h0, 0.0
    while t < 1.0:
        if time.time() - t0 > tmax:
            status = "timeout"
            break
        tn = min(1.0, t + h)
        Fn = F(tn)
        pred = s + v*(tn - t)
        try:
            sA, iA = muller(Fn, pred, tol=tol)
            sB, iB = muller(Fn, s, tol=tol)
        except RuntimeError:          # an iterate left the region where W can be evaluated
            h /= 2
            if h < hmin:
                status = stalled()
                break
            continue
        sA, sB = complex(sA), complex(sB)
        if not (iA["converged"] and iB["converged"] and abs(sA - sB) < 1e-7*(1 + abs(sA)) and abs(sA - s) < dmax):
            h /= 2
            if h < hmin:
                status = stalled()
                break
            continue
        if sheet_of(sA) != sheet_of(s):
            events.append(dict(kind="sheet_change", t=tn, frm=sheet_of(s), to=sheet_of(sA)))
        k = fixed_pole(sA)
        if k is not None:
            events.append(dict(kind="at_fixed_pole", t=tn, k=k))
        v = (sA - s)/(tn - t)
        corr = abs(sA - pred)
        t, s = tn, sA
        pts.append(dict(t=t, s=[s.real, s.imag]))
        if math.exp(s.real) > wmax:
            status = "escape_infinity"
            break
        if math.exp(s.real) < wmin:
            status = "to_branch_point"
            break
        h = min(hmax, h*1.5) if corr < 0.02*dmax else h
    w = cmath.exp(s)
    return dict(status=status, events=events, points=pts, seconds=time.time() - t0,
                end=dict(t=t, omega=[w.real, w.imag], sheet=sheet_of(s), fixed_pole=fixed_pole(s)))


def track_hybrid(model_at, s0, window=0.05, dps=25, max_switch=12, **kw):
    """Double precision, with `window` in t at `dps` digits wherever the double-precision tracker stalls."""
    opts = dict(DEFAULT, tmax=600, wmin=1e-14, wmax=80.0)
    opts.update(kw)
    A = MP(dps)
    pts, events, secs, t0, s, status = [], [], 0.0, 0.0, complex(s0), "done"
    for i in range(2*max_switch + 1):
        mp_seg = i % 2 == 1
        t1 = min(1.0, t0 + window) if mp_seg else 1.0
        sub = lambda u, B, a=t0, b=t1: model_at(a + (b - a)*u, B)
        log = track(sub, s, A=A if mp_seg else FP, **(dict(opts, tmax=opts["tmax"]*4) if mp_seg else opts))
        for p in log["points"][(1 if pts else 0):]:
            p["t"] = t0 + (t1 - t0)*p["t"]
            pts.append(p)
        events += [dict(e, t=t0 + (t1 - t0)*e["t"]) if "t" in e else e for e in log["events"]]
        secs += log["seconds"]
        s, t0, status = complex(*pts[-1]["s"]), pts[-1]["t"], log["status"]
        if status == "done" and t0 >= 1.0:
            break
        if status not in ("done", "stall") or (mp_seg and status == "stall"):
            break
        events.append(dict(kind="switch_fp" if mp_seg else "switch_mp", t=t0))
    w = cmath.exp(s)
    return dict(status=status, events=events, points=pts, seconds=secs,
                end=dict(t=t0, omega=[w.real, w.imag], sheet=sheet_of(s)))
