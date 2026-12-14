import os
import sys
from functools import lru_cache

sys.setrecursionlimit(10000)


def mis_size(adj, mask):
    """Exact maximum independent set size of the subgraph induced by mask.

    Branch and reduce over vertex bitmasks: a vertex of degree at most one
    can always be taken, otherwise branch on a vertex of maximum degree
    (take it, removing its neighbours, or drop it). Memoised on the mask.
    """

    @lru_cache(maxsize=None)
    def solve(m):
        taken = 0
        while m:
            # Scan degrees once: find a reducible vertex and the branch vertex.
            branch_v = -1
            branch_deg = -1
            reducible = -1
            mm = m
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                mm ^= lsb
                d = (adj[v] & m).bit_count()
                if d <= 1:
                    reducible = v
                    break
                if d > branch_deg:
                    branch_deg = d
                    branch_v = v
            if reducible >= 0:
                # Isolated or leaf vertex: some maximum independent set
                # contains it, so take it and remove it with its neighbour.
                taken += 1
                m &= ~(adj[reducible] | (1 << reducible))
                continue
            if branch_deg == 2:
                # Every remaining vertex has degree two: disjoint cycles.
                # A cycle of length L contributes L // 2.
                rest = m
                total = taken
                while rest:
                    # Walk one cycle.
                    start = (rest & -rest).bit_length() - 1
                    length = 0
                    prev = -1
                    cur = start
                    while True:
                        length += 1
                        rest &= ~(1 << cur)
                        nxt = adj[cur] & m & ~(1 << prev) if prev >= 0 else adj[cur] & m
                        if not nxt:
                            break
                        prev, cur = cur, (nxt & -nxt).bit_length() - 1
                        if cur == start:
                            break
                    total += length // 2
                return total
            bit = 1 << branch_v
            take = 1 + solve(m & ~(adj[branch_v] | bit))
            drop = solve(m & ~bit)
            return taken + (take if take >= drop else drop)
        return taken

    return solve(mask)


def mis_bbmc(adj, comp):
    """Exact maximum independent set size via a bitset maximum-clique
    branch and bound (Tomita-style colouring bound) on the complement
    graph. Strong on dense and near-regular graphs, where the colouring
    bound prunes hard; the branch-and-reduce solver above is kept for
    sparse, irregular graphs where leaf reductions cascade."""
    # Relabel by ascending degree: in the complement these are the
    # highest-degree vertices, which colour first and bound best.
    verts = sorted(comp, key=lambda v: adj[v].bit_count())
    n = len(verts)
    idx = {v: i for i, v in enumerate(verts)}
    mask = 0
    for v in verts:
        mask |= 1 << v
    cadj = [0] * n
    for i, v in enumerate(verts):
        cm = mask & ~adj[v] & ~(1 << v)
        cmask = 0
        while cm:
            lsb = cm & -cm
            cmask |= 1 << idx[lsb.bit_length() - 1]
            cm ^= lsb
        cadj[i] = cmask

    # Greedy clique in the complement = greedy independent set: a lower
    # bound that lets the colouring bound prune from the start.
    best = 0
    p = (1 << n) - 1
    while p:
        bv = -1
        bd = -1
        mm = p
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            mm ^= lsb
            d = (cadj[v] & p).bit_count()
            if d > bd:
                bd = d
                bv = v
        best += 1
        p &= cadj[bv]

    def expand(depth, cand):
        nonlocal best
        # Greedy colouring of the complement graph: order + colour numbers.
        order = []
        colors = []
        rest = cand
        color = 0
        while rest:
            color += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                colors.append(color)
                rest &= ~lsb
                avail &= ~lsb
                avail &= ~cadj[v]
        prefix = 0
        prefixes = []
        for v in order:
            prefixes.append(prefix)
            prefix |= 1 << v
        for i in range(len(order) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            v = order[i]
            new_cand = cadj[v] & prefixes[i]
            if new_cand:
                expand(depth + 1, new_cand)
            elif depth + 1 > best:
                best = depth + 1

    expand(0, (1 << n) - 1)
    return best


def matching_size(adj, verts, color):
    """Maximum bipartite matching size (Kuhn's algorithm, small graphs)."""
    match_to = {}

    def try_augment(v, seen):
        nbrs = adj[v]
        while nbrs:
            lsb = nbrs & -nbrs
            u = lsb.bit_length() - 1
            nbrs ^= lsb
            if u in seen:
                continue
            seen.add(u)
            if u not in match_to or try_augment(match_to[u], seen):
                match_to[u] = v
                return True
        return False

    size = 0
    for v in verts:
        if color[v] == 0 and try_augment(v, set()):
            size += 1
    return size


def cover_size(n, adj):
    """Minimum vertex cover size: split into components; bipartite
    components are answered by Koenig's theorem (cover = matching),
    the rest by n - (maximum independent set)."""
    remaining = 0
    for v in range(n):
        if adj[v]:
            remaining |= 1 << v
    answer = 0
    while remaining:
        # Breadth-first component walk with a two-colouring attempt.
        start = (remaining & -remaining).bit_length() - 1
        comp = [start]
        color = {start: 0}
        bipartite = True
        head = 0
        while head < len(comp):
            v = comp[head]
            head += 1
            nbrs = adj[v]
            while nbrs:
                lsb = nbrs & -nbrs
                u = lsb.bit_length() - 1
                nbrs ^= lsb
                if u not in color:
                    color[u] = color[v] ^ 1
                    comp.append(u)
                elif color[u] == color[v]:
                    bipartite = False
        mask = 0
        for v in comp:
            mask |= 1 << v
        remaining &= ~mask
        if bipartite:
            answer += matching_size(adj, comp, color)
        else:
            degs = [adj[v].bit_count() for v in comp]
            avg = sum(degs) / len(degs)
            var = sum((d - avg) ** 2 for d in degs) / len(degs)
            if avg >= 9 or (avg >= 4.5 and var <= 1.5):
                answer += len(comp) - mis_bbmc(adj, comp)
            else:
                answer += len(comp) - mis_size(adj, mask)
    return answer


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    if not nums:
        answers = []
    else:
        pos = 0
        t = nums[pos]
        pos += 1
        answers = []
        for _ in range(t):
            n = nums[pos]
            m = nums[pos + 1]
            pos += 2
            adj = [0] * n
            for _ in range(m):
                u = nums[pos]
                v = nums[pos + 1]
                pos += 2
                if u != v:
                    adj[u] |= 1 << v
                    adj[v] |= 1 << u
            answers.append(str(cover_size(n, adj)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        if answers:
            fh.write("\n".join(answers))
            fh.write("\n")


if __name__ == "__main__":
    main()
