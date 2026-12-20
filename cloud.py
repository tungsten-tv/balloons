"""A bunch of balloons, every one simulated: soft balls that push up, push each other apart and are held by a string each
to one point. A string is as long as its balloon needs to reach its place. Gives where they settle, how long the strings
are, and what the whole bunch can lift.

    python cloud.py settle N [out.npz]      the settled bunch     |   python cloud.py table      the lift against the number
Party balloon (facts B1-B3): 30 cm across, 10 g of lift after its own weight. String: grams a metre (facts B5, B6)."""
import sys, time, json
import numpy as np, numba as nb
R = 0.15; LIFT = 10.0; RIBBON, THREAD = 0.33, 0.027; GAP = 2.0; PACK = 0.60                    # m, g, g/m, m of bare string under the bunch


@nb.njit(parallel=True, fastmath=True, cache=True)
def grid(P, lo, h, nx, ny, nz):
    n = len(P); key = np.empty(n, np.int64)
    for i in nb.prange(n):
        a = min(max(int((P[i, 0] - lo[0]) / h), 0), nx - 1); b = min(max(int((P[i, 1] - lo[1]) / h), 0), ny - 1); c = min(max(int((P[i, 2] - lo[2]) / h), 0), nz - 1)
        key[i] = (c * ny + b) * nx + a
    return key


@nb.njit(fastmath=True, cache=True)
def sort(key, m):
    st = np.zeros(m + 1, np.int64)
    for k in key: st[k + 1] += 1
    for i in range(m): st[i + 1] += st[i]
    at = st[:-1].copy(); od = np.empty(len(key), np.int64)
    for i in range(len(key)): od[at[key[i]]] = i; at[key[i]] += 1
    return st, od


@nb.njit(parallel=True, fastmath=True, cache=True)
def push(P, Q, st, lo, h, nx, ny, nz, d, L, up, A, relax):
    """One pass over balls sorted by cell: move up, part the overlapping pairs, hold by the string. P in, Q out."""
    n = len(P); worst = 0.0; tot = 0.0
    for i in nb.prange(n):
        x, y, z = P[i, 0], P[i, 1], P[i, 2] + up[i]; a = min(max(int((x - lo[0]) / h), 0), nx - 1); b = min(max(int((y - lo[1]) / h), 0), ny - 1); c = min(max(int((z - lo[2]) / h), 0), nz - 1)
        sx = sy = sz = 0.0; m = 0
        for cc in range(max(c - 1, 0), min(c + 2, nz)):
            for bb in range(max(b - 1, 0), min(b + 2, ny)):
                k0 = (cc * ny + bb) * nx
                for j in range(st[k0 + max(a - 1, 0)], st[k0 + min(a + 1, nx - 1) + 1]):
                    if j == i: continue
                    dx = x - P[j, 0]; dy = y - P[j, 1]; dz = z - P[j, 2] - up[j]; q = dx * dx + dy * dy + dz * dz
                    if q < d * d and q > 1e-12:
                        q = np.sqrt(q); g = 0.5 * (d - q) / q; sx += g * dx; sy += g * dy; sz += g * dz; m += 1; tot += d - q
        if m: f = relax / max(1.0, m * 0.5); x += f * sx; y += f * sy; z += f * sz
        dx = x - A[0]; dy = y - A[1]; dz = z - A[2]; q = np.sqrt(dx * dx + dy * dy + dz * dz)
        if q > L[i]: g = L[i] / q; x = A[0] + g * dx; y = A[1] + g * dy; z = A[2] + g * dz
        Q[i, 0] = x; Q[i, 1] = y; Q[i, 2] = z
    return tot / n


def radius(n, r=R): return (3 * n * (4 / 3 * np.pi * r ** 3) / PACK / (4 * np.pi)) ** (1 / 3)


def places(n, r=R, gap=GAP, seed=0, pull=0.35):
    """Where each balloon is meant to go: a ball sitting `gap` above the knot, drawn out a little towards it."""
    g = np.random.default_rng(seed); B = radius(n, r); u = g.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1)[:, None]; p = u * (B * g.random(n) ** (1 / 3))[:, None]
    t = np.clip(-p[:, 2] / B, 0, 1); p[:, :2] *= (1 - pull * t ** 1.5)[:, None]; p[:, 2] -= 0.25 * B * t ** 2; p[:, 2] += gap + 1.25 * B; return p.astype(np.float32)


def settle(n, r=R, gap=GAP, seed=0, steps=600, w=RIBBON, say=False):
    T = places(n, r, gap, seed); L = np.linalg.norm(T, axis=1).astype(np.float32); P = T + np.random.default_rng(seed + 1).normal(0, r * .3, T.shape).astype(np.float32); d = 2 * r; h = d * 1.02; A = np.zeros(3, np.float32)
    ids = np.arange(n); t0 = time.time()
    for k in range(steps):
        lo = P.min(0) - h; nx, ny, nz = (np.ceil((P.max(0) - lo) / h).astype(int) + 1); key = grid(P, lo, h, nx, ny, nz); st, od = sort(key, int(nx) * int(ny) * int(nz)); P, L, ids = P[od], L[od], ids[od]
        for _ in range(3):
            up = np.full(n, r * 0.02 * (1 - k / steps), np.float32); Q = np.empty_like(P); o = push(P, Q, st, lo, h, nx, ny, nz, d, L, up, A, 1.0); P = Q
        if say and k % 50 == 0: print(k, f"overlap {o / d:.4f} of a balloon, {time.time() - t0:.0f} s", flush=True)
    s = np.linalg.norm(P, axis=1); return P, L, ids, dict(n=n, overlap=float(o / d), width=float(np.ptp(P[:, 0]) + d), top=float(P[:, 2].max() + r), string=float(s.mean()), longest=float(s.max()))


def lift(n, mean, w): return n * (LIFT - w * mean) / 1000                                                                    # kg


if __name__ == "__main__":
    if sys.argv[1] == "settle":
        P, L, ids, s = settle(int(float(sys.argv[2])), say=True, steps=int(sys.argv[4]) if len(sys.argv) > 4 else 600); print(json.dumps(s)); np.savez(sys.argv[3], P=P, L=L, ids=ids, info=json.dumps(s)) if len(sys.argv) > 3 else 0
    else:
        print("     number  wide (m)  top (m)  mean string (m) overlap | lift kg: no string, ribbon, thread")
        for n in (100, 1000, 7000, 10000, 20622, 60000, 120000, 200000, 400000):
            P, L, ids, s = settle(n, steps=400); print(f"{n:11,} {s['width']:8.1f} {s['top']:8.1f} {s['string']:10.1f} {s['overlap']:12.4f} | {n * .01:9.0f} {lift(n, s['string'], RIBBON):9.0f} {lift(n, s['string'], THREAD):9.0f}", flush=True)
