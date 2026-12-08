"""The figures of the paper, drawn from data/ into paper/fig/.

    python scripts/figures.py              all figures
    python scripts/figures.py threshold    one figure: plane, muplane, gallery_arc, gallery_deep, twopaths,
                                           threshold, betaplane, darboux
"""
import cmath
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

from qnmcontinuation import plotstyle as style
from qnmcontinuation.store import DATA

style.use()
PATHS = DATA / "l2_paths"
BP = DATA / "branch_points"
ZER = DATA / "zerilli"
FIG = DATA.parent / "paper" / "fig"
GHOST = style.shade(0.3)
DASH = (0, (3, 2))
DOTS = (0, (1, 1.5))
FIGURES = ("plane", "muplane", "gallery_arc", "gallery_deep", "twopaths", "threshold", "betaplane", "darboux")


def load(p):
    return json.loads(Path(p).read_text())


def g0(l):
    return float(l*(l + 1))


def cplx(v):
    return complex(v.strip("()").replace(" ", "")) if isinstance(v, str) else complex(*v)


def mu_arc(tau, lam):
    a = 0.5 + tau*(-1j - 0.5)
    return -(lam - 1) - lam/a**2


def mu_deep(t, R=10.0):
    t = np.asarray(t, float)
    out = np.where(t < 1/3, -(1 + 3*(R - 1)*t), 0j)
    mid = (t >= 1/3) & (t < 2/3)
    out = np.where(mid, -R*np.exp(1j*math.pi*(3*t - 1)), out)
    return np.where(t >= 2/3, R - (R - 1)*(3*t - 2), out)


def branch_points(l):
    out = []
    for f in sorted((BP/("model" if l is None else f"l{l}")).glob("n*.json")):
        d = load(f)
        w = complex(float(d["w"][0]), float(d["w"][1]))
        gam = -cmath.exp(w)
        out.append((d["n"], gam if l is None else gam/g0(l), float(d["s"][1])/math.pi))
    return out


def tracks_l2():
    return ({r["n"]: r for r in load(PATHS/"arc.json")}, {r["n"]: r for r in load(PATHS/"deep.json")})


def qnms():
    return {r["n"]: cplx(r["omega"]) for r in load(PATHS/"qnm.json")}


def split_sheet(x, y, th, edge=1.5):
    pieces, i0 = [], 0
    for i in range(1, len(th)):
        if np.isnan(th[i]) or np.isnan(th[i - 1]):
            continue
        if (th[i] > edge) != (th[i - 1] > edge):
            pieces.append((x[i0:i + 1], y[i0:i + 1], th[i - 1] > edge))
            i0 = i
    pieces.append((x[i0:], y[i0:], np.nanmax(th[i0:]) > edge))
    return pieces


def style_of(carried, up):
    if up:
        return dict(color=style.RED, lw=0.8)
    return dict(color=style.INK, lw=0.9) if carried else dict(color=GHOST, lw=0.7, ls=(0, (3, 1.6)))


def arrow(ax, a, b, color, lw=0):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", color=color, lw=lw))


def fig_plane():
    g = 6.0
    pts = {0: 1.0, 1: 0.0, 2: -3.0}
    fig, ax = plt.subplots(figsize=(style.WIDTH["single"], 2.5))
    ax.set_axis_off()
    ax.set_aspect("equal")
    axis = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=GHOST, lw=0.6)
    ax.annotate("", (8.3, 0), (-8.3, 0), arrowprops=axis)
    ax.annotate("", (0, 4.6), (0, -4.6), arrowprops=axis)
    ax.text(8.3, -0.35, r"$g$", fontsize=8, ha="right", va="top", color=GHOST)
    ax.text(0.3, 4.6, r"$\sigma$", fontsize=8, va="top", color=GHOST)
    ax.text(-4.0, -4.4, "wells", fontsize=7, ha="center", color=GHOST, style="italic")
    ax.text(4.0, -4.4, "barriers", fontsize=7, ha="center", color=GHOST, style="italic")

    def wavy(a, b, amp, k, phase=0.0, **kw):
        a, b = np.array(a), np.array(b)
        t = np.linspace(0, 1, 400)
        d = b - a
        nrm = np.array([-d[1], d[0]])/np.hypot(*d)
        off = amp*np.sin(np.pi*t)*(np.sin(np.pi*t*k + phase) + 0.6)
        xy = a[None, :] + t[:, None]*d[None, :] + off[:, None]*nrm[None, :]
        ax.plot(xy[:, 0], xy[:, 1], solid_capstyle="round", **kw)
        m = int(0.62*len(t))
        ax.annotate("", xy[m + 3], xy[m - 3], arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2",
                                                            color=kw.get("color"), lw=0))

    soft = dict(color=style.shade(0.55), lw=0.8, zorder=3)
    wavy((-g, -1.0), (g, -3.0), 1.6, 3.0, 0.3, **soft)
    wavy((-g, 3.0), (g, 1.0), -1.3, 2.0, 1.1, **soft)
    wavy((-g, 0.0), (g, 0.0), 1.1, 4.0, 0.0, **soft)
    t = np.linspace(-1.3, 1.3, 2)
    ax.plot(t*g, t*pts[2], color="#d9877a", lw=0.8, zorder=2, solid_capstyle="round")
    ax.text(-7.9, 4.35, "the ray", fontsize=7, color="#c8705f", va="top")
    for s, b in pts.items():
        ax.plot([g], [b], marker="o", ms=4.6, color=style.INK, ls="none", zorder=6)
        ax.plot([-g], [-b], marker="o", ms=4.6, mfc=style.PAPER, mec=style.INK, mew=0.9, ls="none", zorder=6)
        ax.text(g + 0.45, b, rf"$\mathfrak{{s}}={s}$", fontsize=6.5, va="center")
    ax.set(xlim=(-8.6, 8.6), ylim=(-4.7, 4.7))
    fig.tight_layout(pad=0.2)
    style.save(fig, FIG/"plane")


def fig_muplane():
    tau = np.linspace(0, 1, 2001)
    fig, ax = plt.subplots(figsize=(style.WIDTH["single"], 2.35))
    ax.axhline(0, color=GHOST, lw=0.4, zorder=0)
    ax.axvline(0, color=GHOST, lw=0.4, zorder=0)
    rot = -np.exp(1j*math.pi*tau)
    arc = mu_arc(tau, 1.0)
    deep = mu_deep(tau)
    ax.plot(rot.real, rot.imag, color=style.INK, lw=0.8, ls=(0, (1, 1.4)))
    ax.plot(arc.real, arc.imag, color=style.INK, lw=1.2)
    ax.plot(deep.real, deep.imag, color=GHOST, lw=1.0, ls=DASH)
    for n, m, _ in branch_points(2):
        mk = "D" if n == 8 else "o"
        ax.plot(m.real, m.imag, marker=mk, ms=3.2 if n == 8 else 2.8, mfc="white" if n == 8 else style.RED,
                mec=style.RED, mew=0.8, ls="none", zorder=4)
        if n in (6, 7, 9):
            ax.text(m.real + (-0.45 if n == 6 else 0.45), m.imag, f"{n}", fontsize=6, color=style.RED,
                    ha="right" if n == 6 else "left", va="center")
    ax.plot(1, 0, marker="x", ms=5, mew=1.1, color=style.INK, ls="none", zorder=5)
    ax.plot(-1, 0, marker="o", ms=3.5, mfc="white", mec=style.INK, mew=0.9, ls="none", zorder=5)
    ax.text(-3.2, -4.4, r"$\lambda=1$", fontsize=6.5, color=style.INK, ha="right")
    ax.text(-7.6, -7.4, "deep", fontsize=6.5, color=GHOST, ha="right")
    ax.set(xlim=(-11, 11), ylim=(-10.8, 1.2), xlabel=r"$\mathrm{Re}\,\mu$", ylabel=r"$\mathrm{Im}\,\mu$")
    ax.set_aspect("equal")
    style.paper(ax)
    fig.tight_layout()
    style.save(fig, FIG/"muplane")


def arrow_on(ax, w, tt, t0, scale=7):
    j = int(np.clip(np.searchsorted(tt, t0), 2, len(tt) - 1))
    ax.add_patch(FancyArrowPatch((w[j - 2].real, w[j - 2].imag), (w[j].real, w[j].imag), arrowstyle="-|>",
                                 mutation_scale=scale, color=style.INK, lw=0.8, shrinkA=0, shrinkB=0, zorder=6))


def gallery(T, name, xl, yl, corners, arrow_ts):
    qnm = qnms()
    data = {n: (np.array(r["t"]), np.exp(np.array([complex(*z) for z in r["traj"]])),
                np.array([z[1] for z in r["traj"]])/math.pi) for n, r in T.items()}
    fig, axs = plt.subplots(2, 5, figsize=(style.WIDTH["double"], 5.0), sharex=True, sharey=True)
    for i, (ax, n) in enumerate(zip(axs.flat, sorted(T))):
        for m, (_, w, _) in data.items():
            if m != n:
                ax.plot(w.real, w.imag, color=style.shade(0.18), lw=0.5)
        ax.plot([0, 0], [yl[0], 0], **style.theory(ls=DASH))
        tt, w, th = data[n]
        special = T[n].get("fixed_pole") == 8
        carried = special or (n in qnm and abs(w[-1] - qnm[n]) < 1e-6)
        for x, _, up in split_sheet(w, w, th):
            kw = style_of(carried, up)
            kw["lw"] = 1.3
            ax.plot(x.real, x.imag, path_effects=style.halo(1.3), zorder=5, **kw)
        for t0 in arrow_ts(n):
            arrow_on(ax, w, tt, t0)
        for tc in corners:
            j = int(np.searchsorted(tt, tc))
            ax.plot([w[j].real], [w[j].imag], "o", ms=2.6, mfc=style.PAPER, mec=style.INK, mew=0.7, zorder=6)
        ax.plot([w[0].real], [w[0].imag], "s", ms=3.2, color=style.INK if carried else GHOST, zorder=6)
        for v in qnm.values():
            ax.plot([v.real], [v.imag], "o", ms=2.0, color=style.shade(0.35), mew=0, zorder=3)
        if special:
            mk = dict(marker="D", ms=4.0, mfc="none", mec=style.RED, mew=0.9)
        elif carried:
            mk = dict(marker="o", ms=3.6, color=style.RED, mew=0)
        else:
            mk = dict(marker="o", ms=4.0, mfc="none", mec=style.RED, mew=0.9)
        ax.plot([w[-1].real], [w[-1].imag], ls="none", zorder=7, **mk)
        ax.set(xlim=xl, ylim=yl)
        style.paper(ax)
        style.panel(ax, i, x=0.05, y=0.04)
        ax.text(0.36, 0.045, f"n = {n}", transform=ax.transAxes, fontsize=8, bbox=dict(fc=style.PAPER, ec="none", pad=1))
    for ax in axs[1]:
        ax.set_xlabel(r"Re $M\omega$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"Im $M\omega$")
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    style.save(fig, FIG/name)


def fig_gallery_arc():
    arc, _ = tracks_l2()
    gallery(arc, "gallery_arc", (-0.75, 0.3), (-2.1, 0.85), (), lambda n: (0.1, 0.45, 0.8) if n <= 6 else (0.45, 0.8))


def fig_gallery_deep():
    _, deep = tracks_l2()
    gallery(deep, "gallery_deep", (-1.45, 0.3), (-2.75, 1.3), (1/3, 2/3),
            lambda n: (0.22, 0.5, 0.8) if n <= 3 else (0.5, 0.8))


def fig_twopaths():
    arc, deep = tracks_l2()
    qnm = qnms()
    fig, axs = plt.subplots(1, 2, figsize=(style.WIDTH["single"], 2.2), sharey=True)
    for j, (b, T) in enumerate(zip(axs, (arc, deep))):
        b.axhline(1.5, **style.theory(ls=DASH))
        for n, r in sorted(T.items()):
            tau = np.array(r["t"])
            s = np.array([complex(*z) for z in r["traj"]])
            carried = n in qnm and abs(cplx(r["omega"]) - qnm[n]) < 1e-6
            special = r.get("fixed_pole") == 8
            th = s.imag/math.pi
            for x, y, up in split_sheet(tau, th, th):
                b.plot(x, y, zorder=4 if up else 3, **style_of(carried or special, up))
            if carried:
                mk = dict(marker="o", ms=2.4, color=style.RED, mew=0)
            elif special:
                mk = dict(marker="D", ms=3.0, mfc="none", mec=style.RED, mew=0.8)
            else:
                mk = dict(marker="o", ms=3.0, mfc="none", mec=style.RED, mew=0.8)
            b.plot([tau[-1]], [th[-1]], ls="none", zorder=7, **mk)
        if j == 1:
            for tc in (1/3, 2/3):
                b.axvline(tc, color=style.INK, lw=0.5, ls=DOTS)
        b.set(xlim=(-0.03, 1.05), ylim=(0.4, 3.6), xlabel=r"$\tau$")
        b.set_xticks([0, 0.5, 1])
        b.set_xticklabels(["0", "0.5", "1"])
        style.paper(b)
        style.panel(b, j, y=0.90)
    axs[0].set_ylabel(r"$\theta/\pi$")
    fig.tight_layout(w_pad=1.2)
    style.save(fig, FIG/"twopaths")


def fig_threshold():
    q = {int(k): v["q"] for k, v in load(BP/"q.json").items()}
    E = branch_points(None)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(style.WIDTH["double"], 2.6))
    for l in (2, 3, 4, 5):
        rows = branch_points(l)
        n = np.array([r[0] for r in rows])
        R = np.array([abs(r[1]) for r in rows])
        arg = np.array([cmath.phase(r[1])/math.pi for r in rows])
        k = style.every(len(n), 8)
        a.plot(n + 0.5, g0(l)*R, **style.ell(l), label=rf"$\ell$ = {l}", ms=3.0, markevery=k)
        b.plot(n, R/(q[l]*(n + 0.5)**2), **style.ell(l), ms=3.0, markevery=k)
        c.plot(n, arg, **style.ell(l), ms=3.0, markevery=k)
    ne = np.array([r[0] for r in E])
    k = style.every(len(ne), 8)
    b.plot(ne, [abs(r[1])/4/(r[0] + 0.5)**2 for r in E], **style.theory(marker="o", ms=2.6, markevery=k))
    c.plot(ne, [cmath.phase(r[1])/math.pi for r in E], **style.theory(marker="o", ms=2.6, markevery=k))
    nn = np.linspace(1.2, 22, 50)
    a.plot(nn, 0.453*nn**2, **style.theory())
    a.set(xscale="log", yscale="log", xlabel="n + 1/2", ylabel=r"$\ell(\ell+1)\,R^*_n$")
    a.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_formatter(NullFormatter())
    b.set(xlabel="n", ylabel=r"$R^*_n\,/\,q_\ell(n+1/2)^2$", ylim=(0.075, 0.12))
    c.set(xlabel="n", ylabel=r"arg $\mu_{\rm EP}\,/\,\pi$", ylim=(-0.57, -0.44))
    a.legend(loc="lower right", fontsize=6.5, handlelength=2.4)
    for i, ax in enumerate((a, b, c)):
        style.paper(ax)
        style.panel(ax, i, x=0.84 if i == 2 else 0.04)
    fig.tight_layout(w_pad=0.6)
    style.save(fig, FIG/"threshold")


def fig_betaplane():
    fig, ax = plt.subplots(figsize=(0.72*style.WIDTH["single"], 2.15))
    th = np.linspace(0, 2*np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color=GHOST, lw=0.5, ls=DOTS, zorder=1)
    ax.axhline(0, color=GHOST, lw=0.4, zorder=0)
    ax.axvline(0, color=GHOST, lw=0.4, zorder=0)
    ax.plot([-1, 1], [0, 0], color=style.INK, lw=1.2, zorder=3)
    ph = np.linspace(-np.pi/2, -np.pi, 80)
    ax.plot(np.cos(ph), np.sin(ph), color=style.RED, lw=1.1, zorder=3)
    ax.plot(-np.cos(ph), -np.sin(ph), color=style.RED, lw=1.0, ls=DASH, zorder=3)
    for x, y in ((np.cos(ph), np.sin(ph)), (-np.cos(ph), -np.sin(ph))):
        j = int(0.55*len(x))
        arrow(ax, (x[j - 2], y[j - 2]), (x[j + 2], y[j + 2]), style.RED)
    ax.plot(-1, 0, marker="s", ms=4.2, color=style.INK, ls="none", zorder=5)
    ax.plot(1, 0, marker="s", ms=4.2, mfc="white", mec=style.INK, mew=0.9, ls="none", zorder=5)
    ax.plot([0, 0], [1, -1], marker="o", ms=3.6, color=style.RED, ls="none", zorder=5)
    ax.text(-0.9, 0.13, "RW", fontsize=6.5, ha="left", va="bottom")
    ax.text(0.84, 0.13, "Z", fontsize=6.5, ha="right", va="bottom")
    ax.text(0.1, 1.08, r"$+i$", fontsize=6.5, color=style.RED, ha="left", va="bottom")
    ax.text(0.1, -1.08, r"$-i$", fontsize=6.5, color=style.RED, ha="left", va="top")
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.4, 1.4), xlabel=r"$\mathrm{Re}\,\beta$", ylabel=r"$\mathrm{Im}\,\beta$")
    ax.set_aspect("equal")
    style.paper(ax)
    fig.tight_layout()
    style.save(fig, FIG/"betaplane")


def fig_darboux():
    T = load(ZER/"taylor.json")
    S = load(ZER/"split40.json")
    col = {n: (style.INK if n < 3 else style.shade(0.35 + 0.1*(n - 3))) for n in range(7)}
    fig, (a, b) = plt.subplots(2, 1, figsize=(0.85*style.WIDTH["single"], 3.9))
    v = np.linspace(0, 1.25, 126)
    for r in sorted((r for r in T if r["rho"] == 1.0), key=lambda r: -r["n"]):
        e = np.array([cplx(z) for z in r["coef"]]).real[:40]
        odd = (np.polyval(e[::-1], v) - np.polyval(e[::-1], -v))/2
        a.plot(v, odd/e[3], color=col[r["n"]], lw=0.9)
    a.plot(v, v + v**3, **style.theory(ls=DASH))
    a.axvline(1, color=style.INK, lw=0.5, ls=DOTS)
    a.set(xlabel=r"$\beta$", ylabel=r"$o_n(\beta)\,/\,e_3$", xlim=(0, 1.25), ylim=(0, 3.4))
    for r in sorted(S, key=lambda r: -r["n"]):
        t, d = np.array(r["t"]), np.maximum(np.array(r["delta"], dtype=float), 1e-44)
        b.plot(t, d, color=col[r["n"]], lw=0.8)
    for tc in (0.25, 0.5, 0.75):
        b.axvline(tc, color=style.INK, lw=0.5, ls=DOTS)
    for tm, name in zip((0.125, 0.375, 0.625, 0.875), ("out", "turn", "back", "break")):
        b.text(tm, 1e-22, name, ha="center", va="center", fontsize=6)
    b.set(yscale="log", xlabel="t", ylabel=r"$|\omega_{\rm Z}-\omega_{\rm RW}|\,/\,|\omega|$",
          xlim=(0, 1), ylim=(1e-44, 1))
    b.set_yticks([1e-40, 1e-30, 1e-20, 1e-10, 1])
    b.set_xticks([0, 0.25, 0.5, 0.75, 1])
    b.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
    for i, ax in enumerate((a, b)):
        style.paper(ax)
        style.panel(ax, i, y=0.86)
    fig.tight_layout(h_pad=0.6)
    style.save(fig, FIG/"darboux")


if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        globals()[f"fig_{name}"]()
