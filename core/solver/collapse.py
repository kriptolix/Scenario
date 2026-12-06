"""Coherence solver inspired by wave function collapse (spec 11).

* variables: cells (or macro-cells); domain: a bit mask of candidate values with weights
* propagation: remove candidates that lose all support among neighbors
* collapse: lowest entropy plus small noise, weighted draw, propagate
* contradiction: reset the domains inside a window of `window_radius` rings, retry up to
  `max_window_retries`, then apply the configured contingency (always logged and counted)
* determinism: one RNG stream, fixed iteration orders, ties broken by variable index
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from core.solver.constraints import Binary, GlobalConstraint


@dataclass
class SolverStats:
    contradictions: int = 0
    window_resets: int = 0
    contingencies: int = 0
    contingency_mode: str = ""
    fixed: int = 0
    events: list[dict] = field(default_factory=list)

    def log(self, **kw):
        if len(self.events) < 200:
            self.events.append(kw)

    def to_dict(self) -> dict:
        return {"contradictions": self.contradictions, "window_resets": self.window_resets,
                "contingencies": self.contingencies, "contingency_mode": self.contingency_mode,
                "fixed": self.fixed, "events": self.events}


class CoherenceSolver:
    def __init__(self, neighbors: Sequence[Sequence[int]], initial: Sequence[int], base_weights: np.ndarray,
                 binary: Binary, rng: np.random.Generator, *, noise: float = 0.15, window_radius: int = 3,
                 max_window_retries: int = 6, contingency: str = "relax_transitions",
                 weight_fn: Callable[[int, list[int]], np.ndarray] | None = None,
                 globals_: Sequence[GlobalConstraint] = (), labels: Sequence | None = None):
        self.n = len(neighbors)
        self.nbrs = [list(x) for x in neighbors]
        self.initial = list(initial)
        self.domain = list(initial)
        self.base = np.asarray(base_weights, dtype=float).tolist()
        self.binary, self.alg = binary, binary.algebra
        self.rng = rng
        self.noise, self.window_radius = float(noise), int(window_radius)
        self.max_retries, self.contingency = int(max_window_retries), contingency
        self.weight_fn, self.globals = weight_fn, list(globals_)
        self.labels = labels
        self.collapsed = [False] * self.n
        self.value = [-1] * self.n
        self.relaxed = [False] * self.n
        self.fixed = [False] * self.n
        self.version = [0] * self.n
        self.attempts: dict[int, int] = {}
        self.heap: list[tuple[float, int, int]] = []
        self.stats = SolverStats(contingency_mode=contingency)
        self._pool = rng.random(65536)
        self._pi = 0
        self._ln = {}

    # ------------------------------------------------------------------ helpers
    def _rand(self) -> float:
        if self._pi >= len(self._pool):
            self._pool = self.rng.random(65536)
            self._pi = 0
        r = self._pool[self._pi]
        self._pi += 1
        return float(r)

    def _entropy(self, v: int) -> float:
        bits = self.alg.bits(self.domain[v])
        if len(bits) <= 1:
            return 0.0
        w = self.base[v]
        s = h = 0.0
        for b in bits:
            x = w[b]
            if x > 0:
                s += x
                h += x * math.log(x)
        if s <= 0:
            return math.log(len(bits))
        return math.log(s) - h / s

    def _push(self, v: int) -> None:
        heapq.heappush(self.heap, (self._entropy(v) + self.noise * self._rand(), v, self.version[v]))

    def _window(self, centre: int, radius: int) -> set[int]:
        seen = {centre}
        frontier = [centre]
        for _ in range(radius):
            nxt = []
            for x in frontier:
                for u in self.nbrs[x]:
                    if u not in seen:
                        seen.add(u)
                        nxt.append(u)
            frontier = nxt
        return seen

    # ------------------------------------------------------------------ constraint propagation
    def propagate(self, queue: Sequence[int]) -> int | None:
        """Arc-consistency pass. Returns a variable whose domain became empty, or None."""
        q = deque(queue)
        queued = set(queue)
        D, alg = self.domain, self.alg
        while q:
            x = q.popleft()
            queued.discard(x)
            allowed = alg.allowed(D[x])
            src_relaxed = self.relaxed[x]
            for u in self.nbrs[x]:
                if self.relaxed[u]:
                    continue
                du = D[u]
                nu = du & allowed
                if nu == du:
                    continue
                if nu == 0:
                    if src_relaxed:          # a relaxed variable never empties a neighbor
                        continue
                    return u
                D[u] = nu
                self.version[u] += 1
                if not self.collapsed[u]:
                    self._push(u)
                if u not in queued:
                    queued.add(u)
                    q.append(u)
        return None

    def fix(self, var: int, value: int) -> bool:
        """Pre-assign a variable (locks). Returns False if the value is outside the domain."""
        if not (self.initial[var] >> value & 1):
            return False
        self.fixed[var] = True
        self.stats.fixed += 1
        self.domain[var] = 1 << value
        self.collapsed[var] = True
        self.value[var] = value
        return True

    def _assign(self, v: int, val: int) -> int | None:
        self.domain[v] = 1 << val
        self.collapsed[v] = True
        self.value[v] = val
        self.version[v] += 1
        for g in self.globals:
            g.on_collapse(v, val, self)
        return self.propagate([v])

    # ------------------------------------------------------------------ drawing
    def _draw(self, v: int) -> int:
        bits = self.alg.bits(self.domain[v])
        if not bits:                                   # a domain emptied by a relaxed neighbor: fall back to the unary domain
            self.domain[v] = self.initial[v] or self.alg.full
            bits = self.alg.bits(self.domain[v])
        if len(bits) == 1:
            return bits[0]
        w = [self.base[v][b] for b in bits]
        if self.weight_fn is not None:
            vals = [self.value[u] for u in self.nbrs[v] if self.collapsed[u]]
            if vals:
                fac = self.weight_fn(v, vals)
                w = [x * float(fac[b]) for x, b in zip(w, bits)]
        for g in self.globals:
            w = g.adjust_weights(v, bits, w, self)
        tot = sum(w)
        if tot <= 0:
            return bits[int(self._rand() * len(bits)) % len(bits)]
        r = self._rand() * tot
        acc = 0.0
        for b, x in zip(bits, w):
            acc += x
            if r < acc:
                return b
        return bits[-1]

    # ------------------------------------------------------------------ contradictions
    def _contingency(self, f: int) -> int | None:
        cand = self.alg.bits(self.initial[f]) or self.alg.bits(self.alg.full)
        nvals = [self.value[u] for u in self.nbrs[f] if self.collapsed[u]]
        cw = self.binary.contact_weight
        mode = self.contingency
        best, best_cost = cand[0], float("inf")
        for b in cand:
            w = max(self.base[f][b], 1e-9)
            if mode == "log_only":
                cost = -math.log(w)
            elif mode == "nearest_valid":
                bad = sum(1 for nb in nvals if not self.binary.compat[b, nb])
                cost = bad * 1000.0 - math.log(w)
            else:                                           # relax_transitions: accept the least bad contact
                cost = -math.log(w)
                for nb in nvals:
                    if b != nb:
                        cost += -math.log(max(cw[b, nb], 1e-4))
            if cost < best_cost:
                best, best_cost = b, cost
        self.relaxed[f] = True
        self.stats.contingencies += 1
        self.stats.log(var=(self.labels[f] if self.labels is not None else f), value=best, mode=mode)
        self.domain[f] = 1 << best
        self.collapsed[f] = True
        self.value[f] = best
        self.version[f] += 1
        for g in self.globals:
            g.on_collapse(f, best, self)
        return self.propagate([f])

    def _handle(self, f: int) -> int | None:
        self.stats.contradictions += 1
        n_try = self.attempts.get(f, 0) + 1
        self.attempts[f] = n_try
        if n_try > self.max_retries or self.stats.window_resets > 60 * self.n + 1000:
            return self._contingency(f)
        radius = self.window_radius + (n_try - 1) // 2
        win = [w for w in self._window(f, radius) if not self.fixed[w]]
        self.stats.window_resets += 1
        wset = set(win)
        for w in win:
            self.collapsed[w] = False
            self.value[w] = -1
            self.relaxed[w] = False
            self.domain[w] = self.initial[w]
            self.version[w] += 1
        dead = []
        for w in win:
            for u in self.nbrs[w]:
                if u in wset or self.relaxed[u]:
                    continue
                self.domain[w] &= self.alg.allowed(self.domain[u])
            if self.domain[w] == 0:
                dead.append(w)
        for w in dead:                                    # outside constraints contradict the unary domain
            self.domain[w] = self.initial[w]
            c = self._contingency(w)
            if c is not None:
                return c
        c = self.propagate([w for w in win if not self.collapsed[w]] + [u for w in win for u in self.nbrs[w] if u not in wset])
        for w in win:
            if not self.collapsed[w]:
                self._push(w)
        return c

    # ------------------------------------------------------------------ main loop
    def solve(self) -> np.ndarray:
        # make the whole system arc-consistent first (fixed variables included)
        c = self.propagate(list(range(self.n)))
        while c is not None:
            c = self._handle(c)
        for v in range(self.n):
            if not self.collapsed[v]:
                self._push(v)
        while self.heap:
            _, v, ver = heapq.heappop(self.heap)
            if self.collapsed[v] or ver != self.version[v]:
                continue
            val = self._draw(v)
            c = self._assign(v, val)
            while c is not None:
                c = self._handle(c)
        # anything left (can only happen after window resets) is collapsed now
        for v in range(self.n):
            if not self.collapsed[v]:
                if self.domain[v] == 0:
                    self.domain[v] = self.initial[v]
                c = self._assign(v, self._draw(v))
                while c is not None:
                    c = self._handle(c)
                if not self.collapsed[v]:
                    c = self._assign(v, self._draw(v))
        return np.array(self.value, dtype=np.int64)

    def violations(self) -> int:
        """Number of adjacent pairs whose values are not compatible (should be 0 in normal runs)."""
        comp = self.binary.compat
        bad = 0
        for v in range(self.n):
            for u in self.nbrs[v]:
                if u > v and not comp[self.value[v], self.value[u]]:
                    bad += 1
        return bad
