"""The video's runs: every balloon's path, from the same balls as cloud.py, now in time. Positions are from the knot, in metres.
    python runs.py need|real|person|film|one|thread|big|cut|sag|car|all     -> out/<run>.npz  (Q: int16 positions / scale, at `fps`)"""
import sys, time, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, numba as nb; from cloud import *
OUT = pathlib.Path(__file__).resolve().parent / "out"; RISE = 1.8                                       # m/s: a free party balloon's climb (facts B8)


@nb.njit(parallel=True, fastmath=True, cache=True)
def step(P, Q, st, lo, h, nx, ny, nz, d, L, D, relax, floor):
    """push() with each ball's own drift D (m a pass) and a floor: balls that lie on the ground stay above it."""
    n = len(P)
    for i in nb.prange(n):
        x, y, z = P[i, 0] + D[i, 0], P[i, 1] + D[i, 1], P[i, 2] + D[i, 2]; a = min(max(int((x - lo[0]) / h), 0), nx - 1); b = min(max(int((y - lo[1]) / h), 0), ny - 1); c = min(max(int((z - lo[2]) / h), 0), nz - 1); sx = sy = sz = 0.0; m = 0
        for cc in range(max(c - 1, 0), min(c + 2, nz)):
            for bb in range(max(b - 1, 0), min(b + 2, ny)):
                k0 = (cc * ny + bb) * nx
                for j in range(st[k0 + max(a - 1, 0)], st[k0 + min(a + 1, nx - 1) + 1]):
                    if j == i: continue
                    dx = x - P[j, 0]; dy = y - P[j, 1]; dz = z - P[j, 2]; q = dx * dx + dy * dy + dz * dz
                    if q < d * d and q > 1e-12: q = np.sqrt(q); g = 0.5 * (d - q) / q; sx += g * dx; sy += g * dy; sz += g * dz; m += 1
        if m: f = relax / max(1.0, m * 0.5); x += f * sx; y += f * sy; z += f * sz
        q = np.sqrt(x * x + y * y + z * z)
        if q > L[i]: g = L[i] / q; x *= g; y *= g; z *= g
        Q[i, 0] = x; Q[i, 1] = y; Q[i, 2] = max(z, floor + d / 2)


def film(name, P, L, sec, d=2 * R, w=RIBBON, sub=6, keep=8, rise=RISE, start=None, floor=-1e9, wind=.16, only=None, seed=5, pre=0, **info):
    """Run `sec` seconds at 24 frames, `sub` passes a frame; start (n): when each ball is let go. Saves `keep` frames a second."""
    n = len(P); g = np.random.default_rng(seed); ids = np.arange(n); h = d * 1.02; dt = 1 / 24 / sub; net = np.clip((LIFT - w * L) / LIFT, -1, 1).astype(np.float32) if w else np.ones(n, np.float32); sp = (rise * np.sign(net) * np.sqrt(abs(net)) * g.uniform(.9, 1.1, n)).astype(np.float32); start = np.zeros(n, np.float32) if start is None else start.astype(np.float32); K = []; scale = 32000 / (abs(P).max() * 1.35 + 5); t0 = time.time(); P = P.astype(np.float32); L = L.astype(np.float32); ev = 24 // keep
    for f in range(-pre, int(sec * 24) + 1):
        t = f / 24
        if f >= 0 and f % ev == 0: q = np.empty_like(P); q[ids] = P; K.append(np.round((q if only is None else q[only]) * scale).astype(np.int16))
        for s in range(sub):
            if s % 2 == 0: lo = P.min(0) - h; nx, ny, nz = (np.ceil((P.max(0) - lo) / h).astype(int) + 1); key = grid(P, lo, h, nx, ny, nz); st, od = sort(key, int(nx) * int(ny) * int(nz)); P, L, ids, sp, start = P[od], L[od], ids[od], sp[od], start[od]
            go = start <= t; D = np.zeros_like(P); D[:, 2] = np.where(go, sp * dt, 0); u = wind * dt * np.where(go, np.clip((P[:, 2] - floor) / 6, .2, 1.3) if floor > -1e8 else 1, 0)
            D[:, 0] = u * (np.sin(.9 * t + .10 * P[:, 2]) + .5 * np.sin(2.1 * t + .23 * P[:, 1])); D[:, 1] = u * (.7 * np.sin(.7 * t + 1.3 + .12 * P[:, 2]) + .4 * np.sin(1.7 * t + .2 * P[:, 0])); Q = np.empty_like(P); step(P, Q, st, lo, h, nx, ny, nz, d, L, D, 1.0, floor); P = Q
        if f % 48 == 0: print(name, f"{t:.0f} s, top {P[:, 2].max():.1f} m, {time.time() - t0:.0f} s", flush=True)
    q = np.empty_like(P); q[ids] = P; l = np.empty_like(L); l[ids] = L; l = l if only is None else l[only]
    np.savez(OUT / f"{name}.npz", Q=np.array(K), scale=scale, fps=keep, L=l, info=json.dumps({**info, 'n': n, 'sec': sec})); print(name, np.array(K).shape, f"{time.time() - t0:.0f} s", flush=True); return q


def need(kg, w):
    """The fewest balloons that lift kg, from the simulated bunches' mean string (data/shape.json)."""
    s = json.load(open(pathlib.Path(__file__).resolve().parent / "data/shape.json")); N, M = np.array(s["N"], float), np.array(s["mean"]); c = np.linalg.lstsq(np.c_[np.ones(len(N)), N ** (1 / 3)], M, rcond=None)[0]; x = np.geomspace(100, 2e7, 400000); y = lift(x, c[0] + c[1] * x ** (1 / 3), w); k = np.argmax(y >= kg); return int(x[k]) if y.max() >= kg else None


def joined(n1, n2, ground, gap=GAP, ring=(2.5, 16), over=6.0, seed=0, r=R, pull=.35):
    """A settled bunch of n2, whose outer n2 - n1 start on the ground round the load, let go over `over` seconds."""
    T = places(n2, r, gap, seed, pull); P, L, ids, s = settle(n2, r, gap, seed, steps=300 if n2 > 5e4 else 500); od = np.argsort(np.linalg.norm(P, axis=1)); P, L = P[od], L[od]; g = np.random.default_rng(seed + 9); k = n2 - n1
    a = g.random(k) * 6.283; q = np.sqrt(g.uniform(ring[0] ** 2, ring[1] ** 2, k)); P[n1:] = np.c_[q * np.cos(a), q * np.sin(a), -ground + r + g.random(k) * (k * .03 / (3.14 * ring[1] ** 2)) * 1.6]; L[n1:] = np.maximum(L[n1:], np.linalg.norm(P[n1:], axis=1) + .1) if False else L[n1:]; start = np.zeros(n2); start[n1:] = g.random(k) * over; return P, L, start, s


def one(sec=64, w=RIBBON, ds=.25, length=42., sub=40, seed=4, wide=.005, name="one"):
    """One balloon let go with a very long ribbon, loose on the ground: it lifts a metre more of it for every metre it climbs. The balloon: lift 10 g, 5 g of
    rubber and 18 g of gas and pushed air to move, air drag at 1.8 m/s = its lift. The ribbon: a chain, its own weight, air drag, the ground. Saves 24 a second."""
    n = int(length / ds) + 1; g = np.random.default_rng(seed); mb = .005 + .0026 + .5 * .0173; ml = w / 1000 * ds; G = 9.81; k = LIFT / 1000 * G / RISE ** 2; X = np.zeros((n, 3)); X[0] = (0, 0, 1.0); a = np.cumsum(g.uniform(.5, 1.1, n - 1)); r = .12 + .10 * g.random(n - 1); X[1:] = np.c_[r * np.cos(a), r * np.sin(a) + .05, .01 + np.arange(n - 1)[::-1] * .0004]; V_ = np.zeros_like(X); m = np.full(n, ml); m[0] = mb + ml; dt = 1 / 24 / sub; K = []; c = .5 * 1.2 * 1.2 * wide * ds * .64                       # the ribbon's drag: 5 mm wide, turning as it likes
    for f in range(int(sec * 24) + 1):
        K.append(X.copy()); t = f / 24
        for s_ in range(sub):
            F = np.zeros_like(X); F[:, 2] -= ml * G; F[0, 2] += LIFT / 1000 * G; wnd = np.c_[.22 * (np.sin(.35 * t + .05 * X[:, 2]) + .4 * np.sin(.9 * t + .16 * X[:, 2])), .15 * np.sin(.5 * t + 1 + .07 * X[:, 2]), np.zeros(n)] * np.clip(X[:, 2:] / 8, 0, 1); u = wnd - V_; q = np.linalg.norm(u, axis=1)[:, None]; F[0] += k * q[0] * u[0]
            dr = c * q[1:] * u[1:]; lim = m[1:, None] * abs(u[1:]) / dt * .5; F[1:] += np.clip(dr, -lim, lim); V_ += F / m[:, None] * dt; N = X + V_ * dt; low = N[:, 2] < .01; N[low, 2] = .01; N[low, :2] = X[low, :2] + .2 * (N[low, :2] - X[low, :2])
            for _ in range(30):                                                                      # the ribbon doesn't stretch
                for o in (0, 1):
                    a_, b_ = N[o:-1:2], N[o + 1::2]; e = b_ - a_; l = np.linalg.norm(e, axis=1) + 1e-12; i, j = np.arange(o, n - 1, 2)[:len(e)], np.arange(o + 1, n, 2)[:len(e)]; C = np.maximum(l - ds, 0) / l / (1 / m[i] + 1 / m[j]); N[i] += (C / m[i])[:, None] * e; N[j] -= (C / m[j])[:, None] * e
                N[N[:, 2] < .01, 2] = .01
            V_ = (N - X) / dt; X = N
        if f % 120 == 0: print("one", t, "s: the balloon at", X[0].round(2), flush=True)
    K = np.array(K, np.float32); np.savez(OUT / f"{name}.npz", Q=K, fps=24); print(K.shape, "highest", K[:, 0, 2].max())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); W = sys.argv[1:]; on = lambda k: k in W or "all" in W
    if on("need"):
        for k, w, t in ((70, RIBBON, "person"), (1200, RIBBON, "car"), (1200, THREAD, "car, thread"), (25000, RIBBON, "house"), (25000, THREAD, "house, thread")): print(t, need(k, w))
    if on("real"):                                                                # the 2011 house: 300 balloons 2.4 m across (facts B9)
        P, L, ids, s = settle(300, r=1.22, gap=2.5, steps=900); print(s); film("real", P, L, 30, d=2.44, w=0, rise=1.5, wind=.25, pre=48, **s)
    if on("person"):
        P, L, st, s = joined(7000, 9063, 2.05, ring=(1.5, 9), over=3.0); st[7000:] += 17; print(s); film("person", P, L, 40, start=st, floor=-2.05, pre=72, **s)
    if on("film"):
        P, L, ids, s = settle(20622); print(s); film("film", P, L, 18, pre=48, **s)
    if on("one"): one()
    if on("thread"): one(36, THREAD, .5, 80., 40, 5, .0003, "thread")
    if on("big"):                                                                # bunches seen whole: only the balls near the outside are kept
        for nm, n, w in (("most", 675000, RIBBON), ("house", 2769449, THREAD)):
            P, L, ids, s = settle(n, steps=260 if n < 1e6 else 160); k = slice(None); print(nm, s, flush=True); np.savez(OUT / f"{nm}.npz", P=np.round(P * 500).astype(np.int16), info=json.dumps(s))
    if on("cut"):                                                               # the car's 300,000, all of them, for the look inside
        P, L, ids, s = settle(300000, steps=300); np.savez(OUT / "cut.npz", P=P.astype(np.float32), L=L, info=json.dumps(s))
    if on("sag"):                                                               # 1.6 million: the far ones sink under their own ribbons
        P, L, ids, s = settle(1600000, steps=160); print(s, flush=True); film("sag", P, L, 26, floor=-9.8, keep=3, sub=3, rise=2.6, **s)
    if on("car"):
        P, L, st, s = joined(120000, 300000, 3.0, ring=(3.5, 30), over=14); st[120000:] += 12; print(s); film("car", P, L, 48, start=st, floor=-3.0, rise=3.6, keep=4, pre=24, **s)
