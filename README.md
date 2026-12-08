# Not All Paths Lead to a Black Hole: Continuing Bound States to Quasinormal Modes

Code and data of the paper: everything needed to recompute its data, figures and tables.

The quasinormal modes (QNMs) of a Schwarzschild black hole can be obtained by continuing the bound states of the
inverted potential. This repository does the continuation in the two couplings of the Regge–Wheeler potential,
V = f (g/r² + 2σ/r³). On the complex line through the black hole and its inverted image, bound states and modes
are zeros of one entire function, the regularised Wronskian, and every method of continuation is a path on this line.
Each level has one square-root branch point, and a path carries the level to its mode if it passes outside it.

## Layout

```
src/qnmcontinuation/   the package: Wronskian, Leaver's continued fraction, zero tracking, branch points
scripts/               one script per result of the paper; each writes to data/
data/                  the computed data (JSON), enough to redraw every figure
tests/                 fast checks of the solver
```

## Installation

Python ≥ 3.10.

```
pip install -e ".[test]"
pytest
```

## Reproducing the paper

The figures are drawn from the data in `data/` in a few seconds:

```
python scripts/figures.py          # → paper/fig/
```

| Figure | File | Function in `figures.py` | Data |
|---|---|---|---|
| 1 | `plane` | `fig_plane` | none (schematic) |
| 2 | `muplane` | `fig_muplane` | `branch_points/l2/` |
| 3 | `gallery_arc` | `fig_gallery_arc` | `l2_paths/arc.json`, `qnm.json` |
| 4 | `gallery_deep` | `fig_gallery_deep` | `l2_paths/deep.json`, `qnm.json` |
| 5 | `twopaths` | `fig_twopaths` | `l2_paths/` |
| 6 | `threshold` | `fig_threshold` | `branch_points/l2`–`l5/`, `model/`, `q.json` |
| 7 | `betaplane` | `fig_betaplane` | none (schematic) |
| 8 | `darboux` | `fig_darboux` | `zerilli/taylor.json`, `split40.json` |

The data are recomputed from scratch by `python scripts/reproduce.py` (or `make data`), which runs the scripts
below in this order (run times on 10 cores). Each script skips what is already on disk, so it can be interrupted
and restarted; to recompute a result, delete its files in `data/` first.

| Script | Result | Output | Time |
|---|---|---|---|
| `qnms.py` | mirror QNMs, ℓ = 2–5, checked against Leaver's continued fraction | `qnms.json` | 1 min |
| `l2_paths.py` | levels n = 0–9 of ℓ = 2 along the arc λ = 1 and the deep path (Figs. 3–5); end points at 30 digits | `l2_paths/` | 3 min |
| `branch_points.py` | branch points: bisection on the half-turns, Newton at 40 and 55 digits, extension to n = 20, the model V = γ f/r², loop and square-root tests, ℓ = 6–50 (Figs. 2, 6) | `branch_points/` | 6–7 h |
| `fates.py` | which levels a path carries (Tables I, II) | `fates/` | minutes per path |
| `zerilli.py` | Regge–Wheeler and Zerilli: Taylor coefficients of E_n(β), tracks along the Darboux path, splitting in double precision and at 40 digits (Fig. 8) | `zerilli/` | 10 min + 25 min at 40 digits |
| `checks.py` | the Wronskian against Leaver's continued fraction: fundamental mode at 30 digits, three complex couplings (App. A) | `checks.json` | seconds |
| `tables.py` | radii R*_n, constants c_ℓ, c_ℓ/q_ℓ, C and ε* of the law R*_n ≃ c_ℓ (n + ½)², crossings of the paths (Sec. VI, Tables I, II) | printed | seconds |
| `figures.py` | Figs. 1–8 | `paper/fig/` | seconds |

`make data` runs them in this order. The rows of Tables I and II come from `fates.py`, one path at a time:

```
python scripts/fates.py 2 arc:1 0-9          # ℓ = 2, the arc λ = 1
python scripts/fates.py 2 half-turn:3 0-9    # ℓ = 2, the half-turn of radius 3
python scripts/fates.py 5 arc:1 0-18         # ℓ = 5, the arc λ = 1
```

## Method in brief

- **The function.** The solution regular at the horizon is a Frobenius series whose coefficients, divided by
  Γ(k + 1 − 4iω), are polynomials in ω and the couplings; the outgoing solution is an asymptotic series summed to
  its smallest term at a far point and carried inwards by Taylor steps. Their Wronskian at r = 3 is entire in the
  frequency and the couplings, and lifting ω to s = ln ω reaches every sheet of the frequency (`radial.py`, `sheets.py`).
- **Following a zero.** Along a path, a secant predictor and two Muller corrections that must agree; a step is
  accepted only if the zero moved less than a fixed distance, so that it cannot jump between neighbouring levels.
  Where double precision loses the zero, a window is followed at 25 digits (`track.py`).
- **Branch points.** Half-turns of radius R carry level n for R above a critical radius; bisection in ln R brackets
  it, the fastest step of the last failing run seeds Newton on W = ∂_s W = 0, refined at 40 and 55 digits; the two
  colliding zeros must exchange on a small loop (`branch.py`).

Units G = c = M = 1, time dependence e^{−iωt} (Im ω < 0 for a QNM), tortoise coordinate x = r + 2 ln(r/2 − 1).

## Data format

JSON; complex numbers are `[re, im]`, or pairs of strings at full precision for the branch points.

- `qnms.json` — per ℓ, the mirror QNMs `n`, `s` = ln ω, `omega`, and Leaver's value `leaver`.
- `l2_paths/arc.json`, `deep.json` — per level: the path parameter `t`, the trajectory `traj` of s = ln ω, the end
  point `omega`, its `sheet`, `fixed_pole` (k if the end is ω = −ik/4). `qnm.json`: the end points at 30 digits with
  Leaver's continued fraction at 30 digits.
- `branch_points/l2`…`l50`, `model/` — one file per level: `s` = ln ω and `w` = ln(−γ), γ = ℓ(ℓ+1)μ, at 40 digits;
  `diff`, the distance to the same point refined by Newton at 55 digits (with the 55-digit point, `s55` and `w55`,
  where stored); `a` = ∂²_s W/2 and, where stored, `Ww` = ∂_w W. `brackets/`: the bisection (radii, history, seed);
  `tests/`: `loop_exchange` (n ≤ 10) or `sqrt_spread` (n > 10); `q.json`: q_ℓ of the peak of the potential;
  `derivative.json`: dγ_c/dε at ε = 0.
- `fates/l<ℓ>_<path>.json` — per level: `carried`, the end point `end` and its class (`kind`, `k`); `kind` is
  `timeout` where the tracker hit its wall-clock limit (ℓ = 4, n = 14, 15: lost levels whose tracks are slow).
- `checks.json` — the fundamental mode from the Wronskian and from Leaver's fraction at 30 digits, and their
  difference at three complex couplings.
- `zerilli/taylor.json` — per level n and radius ρ: E_n(β) on |β| = ρ and `coef` = e_j ρ^j;
  `tracks.json`: the tracks with their fates; `split.json`: the relative splitting `delta` against `t` in double
  precision; `split40.json`: the same along the Darboux path with couplings and zeros at 40 digits (`delta` as strings).

## Notes

The figures use the font American Typewriter (macOS); elsewhere matplotlib substitutes a default font.
