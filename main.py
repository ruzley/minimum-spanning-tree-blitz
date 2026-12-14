"""Minimum spanning tree solver.

Reads one graph from /input/<id>.in and writes the exact MST total
weight (or -1 when disconnected) to /output/<id>.out.

Method: Kruskal with edges ordered by an index sort on the weight
array (the sort compares only weights, in C), union-find with path
halving and union by size.  Dense small graphs use Prim on a weight
matrix instead, where the O(n^2) selection/update steps are C-level
min/map operations.  Large inputs are parsed with the json module's
C scanner after turning the space/newline separators into commas;
small inputs use map(int, ...) to avoid the json import cost.
"""
import os


def solve(data):
    if len(data) > 1000000:
        from json import loads
        # Separators become commas; the trailing 0 absorbs the final
        # newline-turned-comma.  It lands past the last edge triple,
        # so the u/v/w slices below still hold exactly the m edges
        # (u gains one harmless extra 0 at the end, never indexed).
        nums = loads(b"[" + data.translate(_TRANS) + b"0]")
    else:
        nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    if n == 1:
        return 0
    if m < n - 1:
        return -1
    u = nums[2::3]
    v = nums[3::3]
    w = nums[4::3]
    del nums, data

    if n <= 700 and m > n * (n - 1) // 4:
        return _prim_dense(n, u, v, w)

    if m > 2 * n:
        # A vertex on no edge makes the answer -1; checking the set
        # of endpoints (C-level hashing) is cheaper than sorting and
        # scanning every edge only to discover that at the end.
        seen = set(u)
        seen.update(v)
        if len(seen) < n:
            return -1
        del seen

    order = sorted(range(m), key=w.__getitem__)
    parent = [-1] * n  # root: -size; otherwise parent index
    total = 0
    need = n - 1
    for i in order:
        ru = u[i]
        while parent[ru] >= 0:
            p = parent[ru]
            gp = parent[p]
            if gp >= 0:
                parent[ru] = gp
                ru = gp
            else:
                ru = p
                break
        rv = v[i]
        while parent[rv] >= 0:
            p = parent[rv]
            gp = parent[p]
            if gp >= 0:
                parent[rv] = gp
                rv = gp
            else:
                rv = p
                break
        if ru != rv:
            if parent[ru] > parent[rv]:
                ru, rv = rv, ru
            parent[ru] += parent[rv]
            parent[rv] = ru
            total += w[i]
            need -= 1
            if not need:
                break
    return total if not need else -1


def _prim_dense(n, u, v, w):
    inf = 1 << 62
    mat = [[inf] * n for _ in range(n)]
    for a, b, wt in zip(u, v, w):
        if wt < mat[a][b]:
            mat[a][b] = mat[b][a] = wt
    row0 = mat[0]
    alive = list(range(1, n))
    dist = [row0[i] for i in alive]
    total = 0
    while alive:
        best = min(dist)
        if best >= inf:
            return -1
        total += best
        k = dist.index(best)
        node = alive.pop(k)
        dist.pop(k)
        if alive:
            row = mat[node]
            dist = list(map(min, dist, map(row.__getitem__, alive)))
    return total


_TRANS = bytes.maketrans(b" \n", b",,")


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    ans = solve(data)
    out = "/output/" + name.rsplit(".", 1)[0] + ".out"
    with open(out, "wb") as f:
        f.write(str(ans).encode())
        f.write(b"\n")


if __name__ == "__main__":
    main()
