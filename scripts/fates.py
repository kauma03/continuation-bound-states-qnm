"""Which levels a path carries (Tables I and II): each mirror QNM n is followed backwards along the path, from the
black hole to the real well where the path starts, and its end point is compared with the bound states of that well.
Level n is carried if it ends on bound state n.

    python scripts/fates.py ELL PATH [n0-n1]      PATH: half-turn:R | arc:λ | deep:R
    e.g. scripts/fates.py 2 arc:1 0-9             → data/fates/l2_arc1.json
"""
import sys
from multiprocessing import Pool

from qnmcontinuation import paths, store
from qnmcontinuation.branch import run_backward


def backward(spec):
    kind, x = spec.split(":")
    x = float(x)
    if kind == "half-turn":
        return paths.half_turn(x)
    forward = paths.arc(x) if kind == "arc" else paths.deep(x)
    return lambda t: forward(1 - t)


def job(args):
    ell, spec, n = args
    qnms = {r["n"]: complex(*r["s"]) for r in store.load("qnms.json")[str(ell)]}
    r = run_backward(ell, n, backward(spec), qnms)
    return dict(n=n, carried=r["carried"], kind=r["kind"], k=r["k"], status=r["log"]["status"],
                end=r["log"]["end"]["omega"])


if __name__ == "__main__":
    ell, spec = int(sys.argv[1]), sys.argv[2]
    n0, n1 = map(int, (sys.argv[3] if len(sys.argv) > 3 else "0-9").split("-"))
    out = f"fates/l{ell}_{spec.replace(':', '').replace('-', '')}.json"
    if store.exists(out):
        print(f"{out} exists; delete it to recompute")
        sys.exit(0)
    with Pool(min(10, n1 - n0 + 1)) as pool:
        rows = pool.map(job, [(ell, spec, n) for n in range(n0, n1 + 1)], chunksize=1)
    store.save(dict(ell=ell, path=spec, levels=rows), out)
    for r in rows:
        print(f"ℓ={ell} {spec} n={r['n']:2d}: {'carried' if r['carried'] else 'lost':8s} end {r['kind']} {r['k']}",
              flush=True)
    print("carried:", [r["n"] for r in rows if r["carried"]])
    # the tracker stops on wall-clock time: on a loaded machine a level can time out and is then not classified
    slow = [r["n"] for r in rows if r["status"] == "timeout"]
    if slow:
        print(f"timed out, not classified: {slow}; delete {out} and rerun on a less loaded machine", flush=True)
