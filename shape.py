"""How the mean string grows with the bunch, to 5 million balloons: simulated sizes, and the formula they follow.   python shape.py"""
import sys, json, pathlib; R_ = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(R_))
import numpy as np; from cloud import *
N, M, W, T = [], [], [], []
for n in (1000, 7000, 20622, 60000, 120000, 250000, 500000, 1000000, 2000000):
    P, L, ids, s = settle(n, steps=220 if n > 4e5 else 400); N.append(n); M.append(s["string"]); W.append(s["width"]); T.append(s["top"]); print(n, {k: round(v, 3) for k, v in s.items()}, round(lift(n, s["string"], RIBBON)), round(lift(n, s["string"], THREAD)), flush=True)
(R_ / "data").mkdir(exist_ok=True); json.dump(dict(N=N, mean=M, width=W, top=T), open(R_ / "data/shape.json", "w"))
N, M = np.array(N, float), np.array(M); A = np.c_[np.ones(len(N)), N ** (1 / 3)]; c = np.linalg.lstsq(A, M, rcond=None)[0]; print("mean string =", c.round(4), "m; worst miss", abs(A @ c - M).max().round(2), "m"); x = np.linspace(1e4, 8e6, 80000); y = lift(x, c[0] + c[1] * x ** (1 / 3), RIBBON)
for w in (0.25, 0.33, 0.40): y = lift(x, c[0] + c[1] * x ** (1 / 3), w); k = y.argmax(); z = x[k:][y[k:] < 0][:1]; print(f"string {w} g/m: most {y[k]:.0f} kg at {x[k]:,.0f} balloons; nothing left at {z}")
