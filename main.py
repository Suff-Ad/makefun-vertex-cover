import os
import sys

# Tunables (measured; see README)
T_MCS = 3.6           # avg-degree threshold for switching to the MCS engine
FOLD_MAX = 14         # fold a degree-2 vertex only up to this folded degree
CROWN_MIN = 12        # apply crown reduction only at/above this core size
GAP_COLOR = 16        # colour bound gate (gap = |P| - (best-cur))
GAP_MATCH = 8         # gate: run matching bound when gap <= this
MCS_SMALL = 9         # candidate size at/below which MCS branches without colouring

BIT = [1 << i for i in range(256)]

# --- Lazy-compiled sparse engine -------------------------------------------------
# The MIS branch-and-reduce engine and kernelization reductions below are only
# needed when a sparse component appears. Keeping them in a string defers their
# bytecode compilation (several ms) on dense-only batches; _ensure_lazy()
# compiles them into the module globals on first use.
_LAZY_SRC = 'def greedy_is(adj, P):\n    # Dynamic min-degree greedy independent set (degree buckets).\n    deg = {}\n    buckets = [[] for _ in range(48)]\n    m = P\n    while m:\n        b = m & -m\n        v = b.bit_length() - 1\n        m ^= b\n        d = (adj[v] & P).bit_count()\n        deg[v] = d\n        buckets[d].append(v)\n    mask = 0\n    cur = 0\n    while P:\n        while cur < 48 and not buckets[cur]:\n            cur += 1\n        if cur >= 48:\n            break\n        v = buckets[cur].pop()\n        if not (P >> v) & 1 or deg[v] != cur:\n            continue\n        mask |= BIT[v]\n        rem = adj[v] & P\n        P &= ~rem & ~BIT[v]\n        while rem:\n            b = rem & -rem\n            u = b.bit_length() - 1\n            rem ^= b\n            nb = adj[u] & P\n            while nb:\n                bb = nb & -nb\n                w = bb.bit_length() - 1\n                nb ^= bb\n                deg[w] -= 1\n                buckets[deg[w]].append(w)\n                if deg[w] < cur:\n                    cur = deg[w]\n    return mask.bit_count(), mask\n\n\ndef color_bound(adj, P, limit, seeded=False):  # greedy colouring bound\n    # Greedy colouring of the complement of G[P]: upper bound on alpha(P).\n    # Classes are cliques of G. Stops early once the bound exceeds `limit`.\n    bound = 0\n    while P:\n        bound += 1\n        if bound > limit:\n            return bound\n        if seeded:\n            mv = -1\n            md = 100\n            m = P\n            while m:\n                b = m & -m\n                v = b.bit_length() - 1\n                m ^= b\n                d = (adj[v] & P).bit_count()\n                if d < md:\n                    md = d\n                    mv = v\n            Q = P & adj[mv]\n            P &= ~BIT[mv]\n        else:\n            b = P & -P\n            v = b.bit_length() - 1\n            P ^= b\n            Q = P & adj[v]\n        while Q:\n            b = Q & -Q\n            v = b.bit_length() - 1\n            P &= ~b\n            Q &= adj[v] & ~b\n    return bound\n\n\ndef crown_reduce(adj, P):\n    # Try to find a crown (H, C): H independent, C = N(H), matching saturates C.\n    # Returns (newP, gain) or None. The candidate is verified before use.\n    partner = {}\n    matched = 0\n    m = P\n    while m:\n        b = m & -m\n        v = b.bit_length() - 1\n        m ^= b\n        if matched & b:\n            continue\n        nb = adj[v] & P & ~matched\n        if nb:\n            u = (nb & -nb).bit_length() - 1\n            partner[v] = u\n            partner[u] = v\n            matched |= b | BIT[u]\n    free = P & ~matched\n    if not free:\n        return None\n    H = free\n    while True:\n        C = 0\n        m = H\n        while m:\n            b = m & -m\n            v = b.bit_length() - 1\n            m ^= b\n            C |= adj[v]\n        C &= P\n        if C & H:\n            return None  # H not independent (or N(H) meets H)\n        # partners of C must lie in H; grow H otherwise\n        grow = 0\n        m = C\n        while m:\n            b = m & -m\n            v = b.bit_length() - 1\n            m ^= b\n            p = partner.get(v, -1)\n            if p < 0:\n                return None  # C vertex unmatched: cannot saturate\n            if not (H >> p) & 1:\n                grow |= BIT[p]\n        if not grow:\n            break\n        H |= grow\n    if not C:\n        return None\n    # Verify H independent (C & H == 0 already ensures no edge inside H? An edge\n    # inside H would put its ends in N(H) = C, caught above. Good.)\n    return P & ~(H | C), H.bit_count()\n\n\ndef fold_vertex(adj, P, v, a, c):\n    # Fold degree-2 vertex v (neighbours a, c nonadjacent) into new vertex w,\n    # mutating adj in place (caller owns adj). Returns new P; the caller\n    # adds the +1 alpha offset.\n    w_nb = (adj[a] | adj[c]) & P & ~(BIT[v] | BIT[a] | BIT[c])\n    w = len(adj)\n    adj.append(w_nb)\n    bw = BIT[w]\n    m = w_nb\n    while m:\n        b = m & -m\n        adj[b.bit_length() - 1] |= bw\n        m ^= b\n    return (P & ~(BIT[v] | BIT[a] | BIT[c])) | bw\n\n\ndef kernelize(adj, P):\n    # Apply degree-0/1, degree-2 triangle/fold and crown reductions.\n    # Returns (adj, P, offset) with alpha(G) = offset + alpha(G[P]).\n    offset = 0\n    degsum = 0\n    while True:\n        acted = False\n        degsum = 0\n        m = P\n        while m:\n            b = m & -m\n            v = b.bit_length() - 1\n            m ^= b\n            if not P & b:\n                continue\n            nb = adj[v] & P\n            d = nb.bit_count()\n            degsum += d\n            if d == 0:\n                P &= ~b\n                offset += 1\n                acted = True\n            elif d == 1:\n                P &= ~nb & ~b\n                offset += 1\n                acted = True\n            elif d == 2:\n                b1 = nb & -nb\n                a = b1.bit_length() - 1\n                c = (nb ^ b1).bit_length() - 1\n                if (adj[a] >> c) & 1:\n                    P &= ~nb & ~b\n                    offset += 1\n                    acted = True\n                else:\n                    w_deg = ((adj[a] | adj[c]) & P).bit_count() - 2\n                    if w_deg <= FOLD_MAX:\n                        P = fold_vertex(adj, P, v, a, c)\n                        offset += 1\n                        acted = True\n        if acted:\n            continue\n        if offset > 0 and P.bit_count() >= CROWN_MIN and degsum < 7 * P.bit_count():  # crown\n            got = crown_reduce(adj, P)\n            if got is not None:\n                P, gain = got\n                offset += gain\n                continue\n        break\n    return adj, P, offset\n\n\ndef split_comps(adj, P):  # split P into connected components\n    comps = []\n    rest = P\n    while rest:\n        b = rest & -rest\n        comp = b\n        frontier = b\n        while frontier:\n            nb_all = 0\n            f = frontier\n            while f:\n                bb = f & -f\n                nb_all |= adj[bb.bit_length() - 1]\n                f ^= bb\n            new = nb_all & P & ~comp\n            comp |= new\n            frontier = new\n        comps.append(comp)\n        rest &= ~comp\n    return comps\n\n\ndef search_alpha(adj, P0, limit):\n    # Returns alpha(P0) exactly if alpha(P0) > limit; otherwise returns a\n    # value <= limit (certifying alpha(P0) <= limit).\n    pc0 = P0.bit_count()\n    best = greedy_is(adj, P0)[0] if pc0 >= 16 else 0\n    if best <= limit:\n        if color_bound(adj, P0, limit) <= limit:\n            return best\n    elif color_bound(adj, P0, best) <= best:\n        return best\n\n    buckets = [[] for _ in range(48)]\n\n    def matching_lb(adj, P, gap):\n        used_buckets = []\n        m = P\n        while m:\n            b = m & -m\n            v = b.bit_length() - 1\n            m ^= b\n            d = (adj[v] & P).bit_count()\n            if not buckets[d]:\n                used_buckets.append(d)\n            buckets[d].append(v)\n        used = 0\n        cnt = 0\n        for d in range(48):\n            bucket = buckets[d]\n            for v in bucket:\n                if (used >> v) & 1:\n                    continue\n                nb = adj[v] & P & ~used\n                if nb:\n                    u = (nb & -nb).bit_length() - 1\n                    used |= BIT[v] | BIT[u]\n                    cnt += 1\n                    if cnt >= gap:\n                        for dd in used_buckets:\n                            buckets[dd] = []\n                        return cnt\n        for dd in used_buckets:\n            buckets[dd] = []\n        return cnt\n\n    def rec(adj, P, cur, deg, lowq):\n        nonlocal best\n        copied = False\n        # reductions via low-degree queue; deg[v] maintained for v in P\n        while lowq:\n            v = lowq.pop()\n            if not (P >> v) & 1:\n                continue\n            nb = adj[v] & P\n            d = nb.bit_count()\n            deg[v] = d\n            if d == 0:\n                cur += 1\n                P &= ~BIT[v]\n            elif d == 1:\n                u = nb.bit_length() - 1\n                cur += 1\n                P &= ~nb & ~BIT[v]\n                m = adj[u] & P\n                while m:\n                    b = m & -m\n                    w = b.bit_length() - 1\n                    m ^= b\n                    deg[w] -= 1\n                    if deg[w] <= 2:\n                        lowq.append(w)\n            elif d == 2:\n                b1 = nb & -nb\n                a = b1.bit_length() - 1\n                c = (nb ^ b1).bit_length() - 1\n                if (adj[a] >> c) & 1:\n                    cur += 1\n                    P &= ~nb & ~BIT[v]\n                    m = (adj[a] | adj[c]) & P\n                    while m:\n                        b = m & -m\n                        w = b.bit_length() - 1\n                        m ^= b\n                        deg[w] -= 1\n                        if deg[w] <= 2:\n                            lowq.append(w)\n                else:\n                    w_deg = ((adj[a] | adj[c]) & P).bit_count() - 2\n                    if w_deg <= FOLD_MAX:\n                        if not copied:\n                            adj = adj[:]\n                            deg = deg[:]\n                            copied = True\n                        P = fold_vertex(adj, P, v, a, c)\n                        cur += 1\n                        w = len(adj) - 1\n                        if w >= len(deg):\n                            deg.extend([0] * (w - len(deg) + 1))\n                        deg[w] = (adj[w] & P).bit_count()\n                        if deg[w] <= 2:\n                            lowq.append(w)\n                        m = adj[w] & P\n                        while m:\n                            b = m & -m\n                            x = b.bit_length() - 1\n                            m ^= b\n                            deg[x] = (adj[x] & P).bit_count()\n                            if deg[x] <= 2:\n                                lowq.append(x)\n        if not P:\n            if cur > best:\n                best = cur\n            return\n        pc = P.bit_count()\n        thr = best if best > limit else limit\n        if cur + pc <= thr:\n            return\n        gap = pc - (thr - cur)\n        if gap <= GAP_MATCH and matching_lb(adj, P, gap) >= gap:\n            return\n        if gap <= GAP_COLOR and color_bound(adj, P, thr - cur) <= thr - cur:\n            return\n        if pc >= 12:\n            comps = split_comps(adj, P)\n            if len(comps) > 1:\n                ubs = [color_bound(adj, C, 100) for C in comps]\n                if cur + sum(ubs) <= thr:\n                    return\n                acc = cur\n                for i, C in enumerate(comps):\n                    rest_ub = sum(ubs[i + 1:])\n                    lim = thr - acc - rest_ub\n                    a = search_alpha(adj, C, lim)\n                    if a <= lim:\n                        return\n                    acc += a\n                    thr = best if best > limit else limit\n                if acc > best:\n                    best = acc\n                return\n        # branch: deg2 vertex if any (folding was refused), else max-degree\n        mv = -1\n        md = -1\n        deg2v = -1\n        m = P\n        while m:\n            b = m & -m\n            v = b.bit_length() - 1\n            m ^= b\n            d = deg[v]\n            if d == 2 and deg2v < 0:\n                deg2v = v\n            if d > md:\n                md = d\n                mv = v\n        if deg2v >= 0:\n            v = deg2v\n            nb = adj[v] & P\n            b1 = nb & -nb\n            a = b1.bit_length() - 1\n            c = (nb ^ b1).bit_length() - 1\n            # branch 1: v in IS\n            P1 = P & ~nb & ~BIT[v]\n            deg1 = deg[:]\n            lowq1 = []\n            m = (adj[a] | adj[c]) & P1\n            while m:\n                b = m & -m\n                w = b.bit_length() - 1\n                m ^= b\n                deg1[w] -= 1\n                if deg1[w] <= 2:\n                    lowq1.append(w)\n            rec(adj, P1, cur + 1, deg1, lowq1)\n            # branch 2: a,c in IS\n            P2 = P & ~adj[a] & ~adj[c] & ~nb & ~BIT[v]\n            deg2 = deg[:]\n            lowq2 = []\n            m = (adj[a] | adj[c]) & P2\n            while m:\n                b = m & -m\n                w = b.bit_length() - 1\n                m ^= b\n                deg2[w] = (adj[w] & P2).bit_count()\n                if deg2[w] <= 2:\n                    lowq2.append(w)\n            rec(adj, P2, cur + 2, deg2, lowq2)\n            return\n        v = mv\n        nb = adj[v] & P\n        # branch 1: v in IS (remove N[v])\n        P1 = P & ~nb & ~BIT[v]\n        deg1 = deg[:]\n        lowq1 = []\n        m = nb\n        while m:\n            b = m & -m\n            u = b.bit_length() - 1\n            m ^= b\n            mm = adj[u] & P1\n            while mm:\n                bb = mm & -mm\n                w = bb.bit_length() - 1\n                mm ^= bb\n                deg1[w] -= 1\n                if deg1[w] <= 2:\n                    lowq1.append(w)\n        rec(adj, P1, cur + 1, deg1, lowq1)\n        # branch 2: v not in IS (remove v)\n        P2 = P & ~BIT[v]\n        deg2 = deg[:]\n        lowq2 = []\n        m = nb\n        while m:\n            b = m & -m\n            w = b.bit_length() - 1\n            m ^= b\n            deg2[w] -= 1\n            if deg2[w] <= 2:\n                lowq2.append(w)\n        rec(adj, P2, cur, deg2, lowq2)\n\n    deg0 = [0] * (len(adj) + 64)\n    lowq0 = []\n    m = P0\n    while m:\n        b = m & -m\n        v = b.bit_length() - 1\n        m ^= b\n        deg0[v] = (adj[v] & P0).bit_count()\n        if deg0[v] <= 2:\n            lowq0.append(v)\n    rec(adj, P0, 0, deg0, lowq0)\n    return best\n\n\ndef mis_br(adj, P0):\n    return search_alpha(adj, P0, -1)\n\n\ndef solve_core(adj, P):\n    # Minimum vertex cover of a kernelized core (may be disconnected).\n    total_tau = 0\n    rest = P\n    while rest:\n        b = rest & -rest\n        comp = b\n        frontier = b\n        color = [0] * len(adj)\n        bipartite = True\n        layer = 0\n        while frontier:\n            nb_all = 0\n            f = frontier\n            while f:\n                bb = f & -f\n                nb_all |= adj[bb.bit_length() - 1]\n                f ^= bb\n            nb_all &= P\n            if nb_all & frontier:\n                bipartite = False\n            new = nb_all & ~comp\n            layer ^= 1\n            if bipartite:\n                m = new\n                while m:\n                    bb = m & -m\n                    color[bb.bit_length() - 1] = layer\n                    m ^= bb\n            comp |= new\n            frontier = new\n        rest &= ~comp\n        verts = []\n        m = comp\n        while m:\n            bb = m & -m\n            verts.append(bb.bit_length() - 1)\n            m ^= bb\n        k = len(verts)\n        if k <= 1:\n            continue\n        if bipartite:\n            total_tau += max_matching_bip(adj, verts, color)\n            continue\n        degsum = 0\n        for v in verts:\n            degsum += (adj[v] & comp).bit_count()\n        total_tau += engine_tau(adj, comp, verts, degsum)\n    return total_tau\n\ndef _tau_kernelized(adj0, comp, verts, k, degsum):\n    # Kernelize a sparse component, then solve its core (lazy-loaded path).\n    adj = adj0[:]\n    adj, P, offset = kernelize(adj, comp)\n    if P == comp and offset == 0:\n        return engine_tau(adj, comp, verts, degsum)\n    if not P:\n        return k - offset\n    return k - offset - (P.bit_count() - solve_core(adj, P))\n'

_lazy_done = False


def _ensure_lazy():
    global _lazy_done
    if not _lazy_done:
        _lazy_done = True
        exec(_LAZY_SRC, globals())



def max_matching_bip(adj, verts, color):
    # Maximum matching size of a bipartite component: greedy-first, then Kuhn.
    left = [v for v in verts if color[v] == 0]
    left.sort(key=lambda v: adj[v].bit_count())
    match_r = [-1] * 64
    matched_l = [0] * 64
    # Greedy pass: match each left vertex to a free neighbour (min-degree first).
    for u in left:
        nb = adj[u]
        while nb:
            b = nb & -nb
            v = b.bit_length() - 1
            nb ^= b
            if match_r[v] < 0:
                match_r[v] = u
                matched_l[u] = 1
                break
    seen = [0] * 64
    stamp = [0]

    def try_k(u):
        nb = adj[u]
        while nb:
            b = nb & -nb
            v = b.bit_length() - 1
            nb ^= b
            if seen[v] == stamp[0]:
                continue
            seen[v] = stamp[0]
            w = match_r[v]
            if w < 0 or try_k(w):
                match_r[v] = u
                return True
        return False

    size = 0
    for u in left:
        if matched_l[u]:
            size += 1
            continue
        stamp[0] += 1
        if try_k(u):
            size += 1
    return size


def tree_cover(adj, verts):  # exact cover size for a tree component
    # Minimum vertex cover of a tree by DP (root at verts[0]).
    parent = [-1] * 64
    order = [verts[0]]
    parent[verts[0]] = verts[0]
    for v in order:
        nb = adj[v]
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            nb ^= b
            if parent[u] < 0:
                parent[u] = v
                order.append(u)
    f = [0] * 64  # v in cover
    g = [0] * 64  # v not in cover
    for v in reversed(order):
        fv = 1
        gv = 0
        nb = adj[v]
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            nb ^= b
            if parent[u] == v:
                fv += f[u] if f[u] < g[u] else g[u]
                gv += f[u]
        f[v] = fv
        g[v] = gv
    r = verts[0]
    return f[r] if f[r] < g[r] else g[r]





















def greedy_clique(cadj, order):
    v0 = order[0]
    cand = cadj[v0]
    mask = BIT[v0]
    for v in order[1:]:
        if (cand >> v) & 1:
            mask |= BIT[v]
            cand &= cadj[v]
    return mask.bit_count(), mask



class _MCSAbort(Exception):
    pass


def max_clique_mcs(cadj, gadj, order, full, node_budget=0):  # MCS max-clique search
    # MCS maximum clique on complement masks cadj (original ids).
    # Highest-bit iteration throughout; colour-cutoff colouring (stop after
    # best-depth+2 classes, overflow vertices kept as one mask branched
    # first); colouring-free branch and bound for tiny candidate sets.
    best, bmask = greedy_clique(cadj, order)
    if len(order) > 1:
        s2, m2 = greedy_clique(cadj, order[::-1])
        if s2 > best:
            best, bmask = s2, m2

    def colour_classes(P, limit, gadj=gadj, BIT=BIT):
        # Returns (classes, overflow): classes are G-clique masks (<= limit
        # of them); overflow holds the remaining vertices (each would need
        # its own class beyond the cutoff).
        classes = []
        ap = classes.append
        PP = P
        nc = 0
        while PP and nc < limit:
            Q = PP
            cls = 0
            while Q:
                i = Q.bit_length() - 1
                b = BIT[i]
                cls |= b
                Q &= gadj[i]
            ap(cls)
            nc += 1
            PP ^= cls
        return classes, PP

    rc, rov = colour_classes(full, best + 3)
    if not rov and len(rc) <= best:
        return best
    gap = len(rc) - best if not rov else 3
    ccache = {} if gap <= 2 else None
    if ccache is not None:
        ccache[full] = (rc, rov)
    small = MCS_SMALL if gap >= 3 else 8

    nodes = [0]

    def expand(depth, P, pc, bb, classes=None, overflow=0, cadj=cadj, gadj=gadj, BIT=BIT, small=small, ccache=ccache, budget=node_budget, nodes=nodes):
        if budget:
            nodes[0] += 1
            if nodes[0] > budget:
                raise _MCSAbort
        while True:
            if depth + pc <= bb:
                return bb
            if pc <= small:
                i = P.bit_length() - 1
                b = BIT[i]
                newP = P & cadj[i]
                if newP:
                    bb = expand(depth + 1, newP, newP.bit_count(), bb)
                elif depth + 1 > bb:
                    bb = depth + 1
                P ^= b
                pc -= 1
                if P and depth + pc > bb:
                    classes = None
                    overflow = 0
                    continue
                return bb
            break
        if classes is None:
            if ccache is not None:
                hit = ccache.get(P)
                if hit is not None:
                    classes, overflow = hit
                    if depth + len(classes) + overflow.bit_count() <= bb:
                        return bb
            if classes is None:
                limit = bb - depth + 2
                classes = [0] * limit
                PP = P
                nc = 0
                while PP and nc < limit:
                    Q = PP
                    cls = 0
                    while Q:
                        i = Q.bit_length() - 1
                        b = BIT[i]
                        cls |= b
                        Q &= gadj[i]
                    classes[nc] = cls
                    nc += 1
                    PP ^= cls
                if nc < limit:
                    del classes[nc:]
                overflow = PP
                if ccache is not None:
                    ccache[P] = (classes, overflow)
                if not overflow and depth + nc <= bb:
                    return bb
        # Overflow vertices first: their colour exceeds the cutoff, so the
        # class bound cannot prune them; branch each in turn.
        while overflow:
            i = overflow.bit_length() - 1
            b = BIT[i]
            overflow ^= b
            newP = P & cadj[i]
            if newP:
                bb = expand(depth + 1, newP, newP.bit_count(), bb)
            elif depth + 1 > bb:
                bb = depth + 1
            P ^= b
            pc -= 1
            if depth + pc <= bb:
                return bb
        ci = len(classes) - 1
        bd = bb - depth
        while ci >= bd:
            cls = classes[ci]
            while cls:
                i = cls.bit_length() - 1
                b = BIT[i]
                cls ^= b
                newP = P & cadj[i]
                if newP:
                    nbb = expand(depth + 1, newP, newP.bit_count(), bb)
                    if nbb != bb:
                        bb = nbb
                        bd = bb - depth
                        if ci < bd:
                            return bb
                elif depth + 1 > bb:
                    bb = depth + 1
                    bd = bb - depth
                    if ci < bd:
                        return bb
                P ^= b
                pc -= 1
            ci -= 1
        return bb

    return expand(0, full, full.bit_count(), best, rc, rov)


def engine_tau(adj, comp, verts, degsum, degs=None, budget=0):  # pick engine, return tau
    # tau of one connected non-bipartite component (adj may grow via folding).
    k = len(verts)
    if degsum == k * (k - 1):
        return k - 1
    if degsum >= T_MCS * k or budget:
        cadj = [0] * len(adj)
        gadj = [0] * len(adj)
        if degs is None:
            degs = [0] * len(adj)
            for v in verts:
                av = adj[v] & comp
                degs[v] = av.bit_count()
                gadj[v] = av
                cadj[v] = comp & ~av & ~BIT[v]
        else:
            for v in verts:
                av = adj[v] & comp
                gadj[v] = av
                cadj[v] = comp & ~av & ~BIT[v]
        order = sorted(verts, key=degs.__getitem__)  # by degree
        return k - max_clique_mcs(cadj, gadj, order, comp, budget)  # tau = k - omega
    _ensure_lazy()
    return k - mis_br(adj, comp)




def solve_component(adj0, comp, verts, color, bipartite, comp_cache, use_memo=True):
    k = len(verts)
    if k <= 1:
        return 0
    degsum = 0
    mindeg = 99
    degs = [0] * len(adj0)
    for v in verts:
        d = (adj0[v] & comp).bit_count()
        degs[v] = d
        degsum += d
        if d < mindeg:
            mindeg = d
    if bipartite:
        if degsum == 2 * (k - 1):
            return tree_cover(adj0, verts)
        return max_matching_bip(adj0, verts, color)
    if degsum == k * (k - 1):
        return k - 1
    key = None
    if use_memo and k >= 8:
        key = (k, tuple(adj0[v] & comp for v in verts))  # memo key
        hit = comp_cache.get(key)
        if hit is not None:
            return hit
    if degsum >= T_MCS * k:
        # Dense enough for MCS: kernelization gains little here, and
        # skipping it avoids compiling the sparse engine on dense batches.
        tau = engine_tau(adj0, comp, verts, degsum, degs)
    elif _lazy_done:
        tau = _tau_kernelized(adj0, comp, verts, k, degsum)
    else:
        # Sparse component but the sparse engine is not compiled yet:
        # try MCS under a node budget; only pay the compile cost if
        # MCS cannot finish quickly (hard sparse instances).
        try:
            tau = engine_tau(adj0, comp, verts, degsum, degs, budget=700)
        except _MCSAbort:
            _ensure_lazy()
            tau = _tau_kernelized(adj0, comp, verts, k, degsum)
    if key is not None:
        comp_cache[key] = tau
    return tau


def solve_graph(n, adj, graph_cache, comp_cache, loops=False):
    gkey = (n, tuple(adj))
    hit = graph_cache.get(gkey)
    if hit is not None:
        return hit
    total = 0
    rest = 0
    sm = 0
    for v in range(n):
        a = adj[v]
        if a:
            rest |= BIT[v]
            if loops and a >> v & 1:
                sm |= BIT[v]
    if sm:
        # Self-loops (outside the brief's format, handled for safety):
        # a looped vertex belongs to every cover; remove it and solve
        # the remainder.
        total = sm.bit_count()
        adj = [a & ~sm for a in adj]
        rest &= ~sm
    color = [0] * n
    comps = []
    while rest:
        b = rest & -rest
        comp = b
        frontier = b
        bipartite = True
        layer = 0
        while frontier:
            nb_all = 0
            f = frontier
            while f:
                bb = f & -f
                nb_all |= adj[bb.bit_length() - 1]
                f ^= bb
            if nb_all & frontier:
                bipartite = False
            new = nb_all & ~comp
            layer ^= 1
            if bipartite:
                m = new
                while m:
                    bb = m & -m
                    color[bb.bit_length() - 1] = layer
                    m ^= bb
            comp |= new
            frontier = new
        rest &= ~comp
        verts = []
        m = comp
        while m:
            bb = m & -m
            verts.append(bb.bit_length() - 1)
            m ^= bb
        comps.append((comp, verts, bipartite))
    single = len(comps) == 1
    for comp, verts, bipartite in comps:
        total += solve_component(adj, comp, verts, color, bipartite, comp_cache,
                                  use_memo=not (single and len(verts) >= 25))
    graph_cache[gkey] = total
    return total


_ED = None  # edge-line table, built lazily for large inputs


def _build_ed():
    TB = [str(i).encode() for i in range(40)]
    return {TB[u] + b" " + TB[v]: (u, BIT[v], v, BIT[u])
            for u in range(40) for v in range(40) if u != v}


def _run_fast(data):
    # Strict-format parse: one dict lookup per edge line. Any deviation
    # from the brief's format raises, and run() falls back to _run_int.
    global _ED
    if _ED is None:
        _ED = _build_ed()
    get = _ED.__getitem__
    lines = data.split(b"\n")
    t = int(lines[0])
    idx = 1
    out = []
    graph_cache = {}
    comp_cache = {}
    BC = int.bit_count
    for _ in range(t):
        ln = lines[idx]
        idx += 1
        sp = ln.find(b" ")
        if sp < 0:
            raise ValueError("bad header")
        n = int(ln[:sp])
        m = int(ln[sp + 1:])
        if n < 1 or n > 40 or m < 0:
            raise ValueError("bad header")
        adj = [0] * n
        end = idx + m
        if end > len(lines):
            raise ValueError("truncated")
        target = n * (n - 1)
        c0 = idx
        while c0 < end:
            c1 = c0 + 256
            if c1 > end:
                c1 = end
            for u, bv, v, bu in map(get, lines[c0:c1]):
                adj[u] |= bv
                adj[v] |= bu
            c0 = c1
            if c0 < end and sum(map(BC, adj)) == target:
                break  # complete graph: remaining lines are duplicates
        idx = end
        out.append(str(solve_graph(n, adj, graph_cache, comp_cache)))
    return ("\n".join(out) + "\n").encode()


def _run_int(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    i = 1
    out = []
    graph_cache = {}
    comp_cache = {}
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        end = i + 2 * m
        B = BIT
        for u, v in zip(nums[i:end:2], nums[i + 1:end:2]):
            adj[u] |= B[v]
            adj[v] |= B[u]
        i = end
        out.append(str(solve_graph(n, adj, graph_cache, comp_cache, loops=True)))
    return ("\n".join(out) + "\n").encode()


def run(data):
    if len(data) > 15000:
        try:
            return _run_fast(data)
        except Exception:
            pass
    return _run_int(data)


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    if os.path.isdir(indir):
        name = None
        for f in os.listdir(indir):
            if f.endswith(".in"):
                name = f
                break
        if name is not None:
            with open(os.path.join(indir, name), "rb") as fh:
                data = fh.read()
            outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
            with open(os.path.join(outdir, name[:-3] + ".out"), "wb") as fh:
                fh.write(run(data))
            return
    if len(sys.argv) > 1:
        with open(sys.argv[1], "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    sys.stdout.buffer.write(run(data))


if __name__ == "__main__":
    main()
