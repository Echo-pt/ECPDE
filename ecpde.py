"""ECPDE, iScience R9, equations (1)-(8)."""
import math
import heapq
from collections import Counter
import networkx as nx


def entropy(weights):
    weights = list(weights)
    total = sum(weights)
    return -math.fsum((w / total) * math.log2(w / total) for w in weights if w)


class ECPDE:
    def __init__(self, graph):
        if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError("Expected a simple undirected graph without self-loops")
        self.G = graph.copy()
        self.degree = dict(self.G.degree())
        self.m = self.G.number_of_edges()
        self.order = {v: i for i, v in enumerate(self.G)}
        self.node_H = {v: entropy(self.degree[u] for u in self.G[v]) for v in self.G}
        self.communities = {}
        self.importance = {}

    def _initialize(self, alpha):
        # (1)-(3). For fixed C, minimizing delta H is equivalent to minimizing H(j).
        h = self.node_H
        tau = alpha * len(h) / (2 * self.m) if self.m else 0
        groups = self.communities = {}
        owner = self.community_of = {}
        sums = {}
        for seed in sorted(h, key=h.get):
            if seed in owner:
                continue
            c = len(groups)
            group = groups[c] = set()
            sums[c] = 0.
            frontier = []
            assigned = set()
            seen = {seed}

            def add(v):
                group.add(v)
                owner[v] = c
                sums[c] += h[v]
                for u in self.G[v]:
                    if u in seen:
                        continue
                    seen.add(u)
                    if u in owner:
                        assigned.add(u)
                    else:
                        heapq.heappush(frontier, (h[u], self.order[u], u))

            add(seed)
            while True:
                size = len(group)
                if frontier and (frontier[0][0] - sums[c]/size)/(size+1) <= tau:
                    add(heapq.heappop(frontier)[2])
                    continue
                # Revisit the boundary after each transfer, including newly exposed nodes.
                for v in sorted(assigned, key=lambda u: (h[u], self.order[u])):
                    old = owner[v]
                    n = len(groups[old])
                    if n > 1 and (sums[c]+h[v])/(size+1) < (sums[old]-h[v])/(n-1):
                        groups[old].remove(v)
                        sums[old] -= h[v]
                        assigned.remove(v)
                        add(v)
                        break
                else:
                    break
        # All vertices were considered as seeds, so none can remain unassigned.

    def _refine(self):
        groups, owner = self.communities, self.community_of
        vol = {c: sum(self.degree[v] for v in nodes) for c, nodes in groups.items()}
        # Compare exact integer gains scaled by 2m^2.
        changed = True
        while changed:
            changed = False
            for v, k in self.degree.items():
                a = owner[v]
                links = Counter(owner[u] for u in self.G[v])
                best, target = 0, a
                for b in sorted(links):
                    gain = 2*self.m*(links[b]-links[a]) - k*(vol[b]-vol[a]+k)
                    if b != a and gain > best:
                        best, target = gain, b
                if target != a:
                    groups[a].remove(v)
                    groups[target].add(v)
                    vol[a] -= k
                    vol[target] += k
                    owner[v] = target
                    changed = True
                    if not groups[a]:
                        del groups[a]

        edges = {c: Counter() for c in groups}
        for u, v in self.G.edges:
            a, b = owner[u], owner[v]
            if a != b:
                edges[a][b] += 1
                edges[b][a] += 1
        heap = []

        def offer(a, b):
            gain = 2*self.m*edges[a][b] - vol[a]*vol[b]
            if gain > 0:
                heapq.heappush(heap, (-gain, min(a,b), max(a,b)))

        for a in edges:
            for b in edges[a]:
                if a < b:
                    offer(a,b)
        while heap:
            neg, a, b = heapq.heappop(heap)
            if a not in groups or b not in groups:
                continue
            if -neg != 2*self.m*edges[a][b] - vol[a]*vol[b]:
                continue
            for v in groups[b]:
                owner[v] = a
            groups[a].update(groups.pop(b))
            vol[a] += vol.pop(b)
            del edges[a][b]
            for t, count in edges.pop(b).items():
                if t != a:
                    del edges[t][b]
                    edges[t][a] += count
                    edges[a][t] += count
            # Only gains incident to the merged community can change.
            for t in edges[a]:
                offer(a,t)

    def detect_communities(self, alpha=1.0):
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("Invalid alpha")
        self.importance = {}
        self.selected_seeds = []
        self._initialize(alpha)
        self._refine()
        return self.communities

    def calculate_importance(self):
        if not self.communities:
            self.detect_communities()
        groups, owner = self.communities, self.community_of
        internal = self.internal = {v: {u for u in self.G[v] if owner[u] == owner[v]}
                                    for v in self.G}
        d = {v: len(ns) for v, ns in internal.items()}
        peak = {c: max(d[v] for v in nodes) for c, nodes in groups.items()}
        weights = {c: 1/math.log2(1+len(nodes)) for c, nodes in groups.items()}
        S, B = {}, {}
        for v in self.G:
            # (4)-(6). Both the neighbors and their degrees are internal.
            S[v] = d[v]/(peak[owner[v]] or 1) * (1+entropy(d[u] for u in internal[v]))
            external = {owner[u] for u in self.G[v]} - {owner[v]}
            B[v] = math.fsum(weights[c] for c in external)
        self.structural_prominence, self.bridging_capacity = S, B
        s, b = max(S.values(), default=0) or 1, max(B.values(), default=0) or 1
        self.importance = {v: S[v]/s + B[v]/b for v in self.G}
        return self.importance

    def select_seeds(self, k):
        if not self.importance:
            self.calculate_importance()
        if not 0 <= k <= len(self.G):
            raise ValueError("Require 0 <= k <= number of nodes")
        scores = self.remaining_scores = self.importance.copy()
        seeds = self.selected_seeds = []
        for _ in range(k):
            v = max(scores, key=scores.get)
            seeds.append(v)
            del scores[v]
            a = self.internal[v]
            for u in self.communities[self.community_of[v]]:
                if u in scores:
                    b = self.internal[u]
                    overlap = len(a & b)
                    if overlap:
                        scores[u] *= 1 - overlap/(len(a)+len(b)-overlap)
        return seeds

    def run(self, k, alpha=1.0):
        self.detect_communities(alpha)
        self.calculate_importance()
        return self.select_seeds(k)

