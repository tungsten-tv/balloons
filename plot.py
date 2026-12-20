"""Draws what a bunch tied to one point can lift, from the simulated bunches in data/shape.json (shape.py).
python plot.py  ->  out/lift.png"""
import json, sys
from pathlib import Path

import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt   # noqa: E702

R = Path(__file__).resolve().parent; sys.path.insert(0, str(R)); from cloud import lift, LIFT, RIBBON   # noqa: E402
s = json.loads((R / "data/shape.json").read_text()); N, M = np.array(s["N"], float), np.array(s["mean"])
c = np.linalg.lstsq(np.c_[np.ones(len(N)), N ** (1 / 3)], M, rcond=None)[0]; x = np.linspace(1e3, 2e6, 4000); y = lift(x, c[0] + c[1] * x ** (1 / 3), RIBBON)
f, ax = plt.subplots(figsize=(9, 5.2))
ax.plot(x / 1e6, x * LIFT / 1000, color="#9aa3ad", lw=2, ls="--"); ax.plot(x / 1e6, y, color="#e07b24", lw=2.4)
ax.axhline(1200, color="#4a7bb7", lw=1.2); ax.text(1.98, 1260, "a small car, 1,200 kg", color="#4a7bb7", ha="right")
ax.annotate("if the strings weighed nothing", (.33, 3300), color="#7a838d", ha="center")
k = y.argmax(); ax.scatter([x[k] / 1e6], [y[k]], color="#e07b24", zorder=3); ax.annotate(f"on ribbon: at most {y[k]:,.0f} kg", (x[k] / 1e6, y[k]), xytext=(0, 10), textcoords="offset points", color="#e07b24", ha="center")
ax.scatter(N / 1e6, lift(N, M, RIBBON), s=22, color="#222", zorder=4, label="simulated bunches")
ax.set_xlim(0, 2); ax.set_ylim(-500, 4000); ax.axhline(0, color="#bbb", lw=.8)
ax.set_xlabel("party balloons, millions"); ax.set_ylabel("what the bunch can lift, kg"); ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False); f.savefig(R / "out/lift.png", dpi=110, bbox_inches="tight"); print("out/lift.png")
