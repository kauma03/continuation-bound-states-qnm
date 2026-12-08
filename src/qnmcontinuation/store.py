"""JSON storage under data/; complex numbers as [re, im], or as strings at full precision."""
import json
from pathlib import Path

import mpmath as mp

DATA = Path(__file__).resolve().parents[2]/"data"


def save(obj, name):
    p = DATA/name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def load(name):
    return json.loads((DATA/name).read_text())


def exists(name):
    return (DATA/name).exists()


def cj(z):
    z = complex(z)
    return [z.real, z.imag]


def cs(z, digits=40):
    z = mp.mpc(z)
    return [mp.nstr(z.real, digits), mp.nstr(z.imag, digits)]


def from_cs(p):
    return mp.mpc(mp.mpf(p[0]), mp.mpf(p[1]))
