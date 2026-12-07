"""Layer 6: hierarchical territories that follow natural barriers (spec 10.7)."""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from core.config import RELIEF_ORDER
from core.layers.landmass import _components, adjacency_matrix
from geometry.anchors import anchors_of, is_hard, resolve_cells
from models.field import coerce
from models.region import Region

NAME = "territory"


# ---------------------------------------------------------------- physical ingredients
def fertility_field(world) -> np.ndarray:
    S, T = world.settings, world.settings.rules["territory"]
    P = T["productivity"]
    mesh, F = world.mesh, world.fields
    land = F["land"]
    n = mesh.n_cells
    biome_tbl = {r.metadata["index"]: r for r in world.regions_of("biome")}
    econ = np.full(n, P["economy"]["none"])
    diff = np.full(n, P["travel_difficulty"]["very_high"])
    for c in np.nonzero(land)[0]:
        r = biome_tbl.get(int(F["biome"][c]))
        if r is None:
            continue
        e = r.properties.get("typical_primary_economy") or []
        econ[c] = max([P["economy"].get(x, 0.0) for x in e] or [P["economy"]["none"]])
        diff[c] = P["travel_difficulty"].get(r.properties.get("properties", {}).get("travel_difficulty", "medium"), 0.5)
    relief = np.array([P["relief"][RELIEF_ORDER[i]] for i in range(len(RELIEF_ORDER))])[F["relief_class"]]
    # water access: river within one cell, coast, lake
    river_cell = np.zeros(n, dtype=bool)
    for f in world.features.values():
        for e in f.properties["edges"]:
            for c in mesh.edges[e, 2:4]:
                if c >= 0:
                    river_cell[c] = True
    lake_cell = F["lake"] >= 0
    coast_cell = np.zeros(n, dtype=bool)
    nb = mesh.neighbor_lists()
    near_river = river_cell.copy()
    near_lake = lake_cell.copy()
    for c in np.nonzero(land)[0].tolist():
        for j in nb[c]:
            near_river[c] |= river_cell[j]
            near_lake[c] |= lake_cell[j]
            coast_cell[c] |= not land[j]
    wa = np.full(n, P["water_access"]["none"])
    wa = np.where(coast_cell, P["water_access"]["coast"], wa)
    wa = np.where(near_lake, P["water_access"]["lake"], wa)
    wa = np.where(near_river, P["water_access"]["river"], wa)
    fert = econ * diff * relief * wa * (1 - F["slope"])
    fert = np.where(land & ~lake_cell, np.maximum(fert, float(T["min_fertility"])), 0.0)
    return fert


def step_costs(world):
    """Cost of stepping into each neighbor (aligned with mesh.nbr_idx)."""
    T = world.settings.rules["territory"]
    mesh, F = world.mesh, world.fields
    friction = np.array([T["friction"][k] for k in RELIEF_ORDER])[F["relief_class"]]
    biome_tbl = {r.metadata["index"]: r for r in world.regions_of("biome")}
    tdc = np.full(mesh.n_cells, T["travel_difficulty_cost"]["very_high"])
    for c in np.nonzero(F["land"])[0]:
        r = biome_tbl.get(int(F["biome"][c]))
        if r is not None:
            tdc[c] = T["travel_difficulty_cost"].get(r.properties.get("properties", {}).get("travel_difficulty", "medium"), 0.2)
    river_edges = {e for f in world.features.values() for e in f.properties["edges"]}
    bio = F["biome"]
    cost = np.zeros(len(mesh.nbr_idx))
    barrier = np.zeros(len(mesh.nbr_idx))
    ridge = float(world.settings.rules["derived"]["ridge_step_m"])
    elev = F["elevation_m"]
    for a in range(mesh.n_cells):
        for k in range(mesh.nbr_ptr[a], mesh.nbr_ptr[a + 1]):
            b = int(mesh.nbr_idx[k])
            c = friction[b] + tdc[b]
            if any(e in river_edges for e in mesh.edge_between(a, b)):
                c += T["river_crossing_penalty"]
                barrier[k] = 1.0
            elif abs(int(elev[a]) - int(elev[b])) >= ridge:
                barrier[k] = 1.0
            if bio[a] != bio[b]:
                c -= T["biome_edge_discount"]
            dist = np.hypot(*(mesh.centroids[a] - mesh.centroids[b])) / mesh.spacing
            cost[k] = max(0.05, c) * dist
    return cost, river_edges, barrier


# ---------------------------------------------------------------- partitioning
class Partitioner:
    def __init__(self, world, rng, ctx, fert, cost, barrier):
        self.w, self.rng, self.ctx = world, rng, ctx
        self.mesh = world.mesh
        self.T = world.settings.rules["territory"]
        self.fert, self.cost, self.barrier = fert, cost, barrier
        self.ptr = self.mesh.nbr_ptr.tolist()
        self.idx = self.mesh.nbr_idx.tolist()
        self.cost_l = cost.tolist()
        self.nbl = self.mesh.neighbor_lists()
        self.bonus = self._bonuses()
        self.locked_labels: set[int] = set()

    def _bonuses(self):
        w, mesh, F, B = self.w, self.mesh, self.w.fields, self.T["seat_bonus"]
        bonus = np.ones(mesh.n_cells)
        deg: dict[int, int] = {}
        for f in w.features.values():
            for e in f.properties["edges"]:
                for v in mesh.edges[e, :2]:
                    deg[int(v)] = deg.get(int(v), 0) + 1
        for v, d in deg.items():
            if d >= 3:
                bonus[mesh.vertex_cells[v]] *= B["confluence"]
        land = F["land"]
        for c in np.nonzero(land)[0].tolist():
            if any(not land[j] for j in self.nbl[c]):
                bonus[c] *= B["coast"]
        bonus[F["relief_class"] == RELIEF_ORDER.index("hills")] *= B["hills"]
        basin = F["basin_id"]
        for b in np.unique(basin[land]):
            members = np.nonzero(basin == b)[0]
            cen = mesh.centroids[members].mean(axis=0)
            bonus[members[np.argmin(np.hypot(*(mesh.centroids[members] - cen).T))]] *= B["basin_center"]
        return bonus

    # ---- seat sampling: weighted Poisson-disk on fertility
    def pick_seeds(self, cells: np.ndarray, k: int, spacing_cells: float, forced=(), boost=None) -> list[int]:
        mesh = self.mesh
        seeds = list(forced)
        wts = self.fert[cells] * self.bonus[cells]
        if boost is not None:
            wts = wts * boost[cells]
        sp = spacing_cells * mesh.spacing
        while len(seeds) < k:
            if seeds:
                d = np.min([np.hypot(*(mesh.centroids[cells] - mesh.centroids[s]).T) for s in seeds], axis=0)
                ok = d >= sp
            else:
                ok = np.ones(len(cells), dtype=bool)
            p = np.where(ok, wts, 0.0)
            if p.sum() <= 0:
                if sp < 0.5 * mesh.spacing:
                    # not enough cells: pick any unused cell
                    free = [c for c in cells.tolist() if c not in seeds]
                    if not free:
                        break
                    seeds.append(int(self.rng.choice(free)))
                    continue
                sp *= 0.85
                continue
            seeds.append(int(cells[self.rng.choice(len(cells), p=p / p.sum())]))
        return seeds

    # ---- weighted multi-source Dijkstra
    def grow(self, allowed: np.ndarray, seeds: list[int], prio: np.ndarray) -> np.ndarray:
        n = self.mesh.n_cells
        label = [-1] * n
        dist = [float("inf")] * n
        ok = allowed.tolist()
        heap = []
        for i, s in enumerate(seeds):
            dist[s] = 0.0
            heap.append((0.0, s, i))
        heapq.heapify(heap)
        ptr, idx, cost = self.ptr, self.idx, self.cost_l
        while heap:
            d, c, i = heapq.heappop(heap)
            if label[c] != -1:
                continue
            label[c] = i
            inv = 1.0 / prio[i]
            for k in range(ptr[c], ptr[c + 1]):
                j = idx[k]
                if ok[j] and label[j] == -1:
                    nd = d + cost[k] * inv
                    if nd < dist[j]:
                        dist[j] = nd
                        heapq.heappush(heap, (nd, j, i))
        return np.array(label, dtype=np.int64)

    def balanced(self, cells: np.ndarray, seeds: list[int], budgets: np.ndarray, fixed_mask: np.ndarray | None = None):
        """Adjust priority weights until every territory is within tolerance of its budget."""
        n = self.mesh.n_cells
        allowed = np.zeros(n, dtype=bool)
        allowed[cells] = True
        if fixed_mask is not None:
            allowed &= ~fixed_mask
        prio = np.ones(len(seeds))
        tol, bal = float(self.T["balance_tolerance"]), float(self.T["size_balance"])
        best, best_err, iters = None, 1e9, 0
        for it in range(int(self.T["balance_max_iterations"])):
            iters = it + 1
            lab = self.grow(allowed, seeds, prio)
            sizes = np.bincount(lab[lab >= 0], minlength=len(seeds)).astype(float)
            err = np.abs(sizes / np.maximum(budgets, 1e-9) - 1.0)
            if err.max() < best_err:
                best, best_err = lab, float(err.max())
            if err.max() <= tol:
                break
            ratio = np.clip(budgets / np.maximum(sizes, 1.0), 0.4, 2.5)
            # a territory's area grows roughly with the square of its priority: take a damped root
            prio = np.clip(prio * ratio ** (0.5 * bal / (1.0 + it / 25.0)), 0.05, 50.0)
        return best, best_err, iters

    # ---- clean-up helpers
    def attach_islands(self, lab: np.ndarray, cells: np.ndarray, policy: str, n_labels: int):
        """Cells that no seed could reach (other land components)."""
        lab = lab.copy()
        free = [c for c in cells.tolist() if lab[c] < 0]
        if not free:
            return lab, n_labels, []
        adj = adjacency_matrix(self.mesh)
        mask = np.zeros(self.mesh.n_cells, dtype=bool)
        mask[free] = True
        comp, sizes = _components(adj, mask)
        new_seats = []
        if policy == "own_territory":
            for ci in range(len(sizes)):
                members = np.nonzero(comp == ci)[0]
                lab[members] = n_labels
                new_seats.append(int(members[np.argmax(self.fert[members])]))
                n_labels += 1
        else:
            have = np.array([c for c in np.nonzero(lab >= 0)[0].tolist() if int(lab[c]) not in self.locked_labels], dtype=np.int64)
            if len(have):
                tree = cKDTree(self.mesh.centroids[have])
                for ci in range(len(sizes)):
                    members = np.nonzero(comp == ci)[0]
                    cen = self.mesh.centroids[members].mean(axis=0)
                    _, j = tree.query(cen)
                    lab[members] = lab[have[j]]
        return lab, n_labels, new_seats

    def smooth(self, lab: np.ndarray, cells: np.ndarray, protected: set[int], passes: int) -> np.ndarray:
        """Border regularization: borders first settle on rivers and ridges, then majority filters (1-ring and 2-ring),
        spur pruning and a morphological opening remove the interlocking tongues that Voronoi-style growth leaves behind."""
        lab = lab.copy()
        inset = np.zeros(self.mesh.n_cells, dtype=bool)
        inset[cells] = True
        for _ in range(int(self.T["barrier_snap_passes"])):
            self._snap(lab, cells, protected, inset)
        for _ in range(passes):
            self._majority(lab, cells, protected, inset)
            self._wide_majority(lab, cells, protected, inset)
        for _ in range(int(self.T["opening_passes"])):
            self._open(lab, cells, protected, inset)
            self._majority(lab, cells, protected, inset)
        return lab

    def _majority(self, lab, cells, protected, inset):
        mesh = self.mesh
        for c in cells.tolist():
            if c in protected:
                continue
            nbs = [(j, l) for j, l in zip(self.nbl[c], mesh.neighbor_lengths(c).tolist()) if inset[j]]
            if not nbs:
                continue
            share: dict[int, float] = {}
            for j, l in nbs:
                share[int(lab[j])] = share.get(int(lab[j]), 0.0) + l
            m = max(share.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            same_n = sum(1 for j, _ in nbs if lab[j] == lab[c])
            spur = same_n <= int(self.T["spur_max_same_neighbors"]) and len(nbs) - same_n >= 2
            if spur:                                            # a spur / thin peninsula: hand it to the neighbor it borders most
                others = {k: v for k, v in share.items() if k != int(lab[c])}
                if others:
                    m = max(others.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if m == lab[c] or (not spur and share[m] < float(self.T["smoothing_majority"]) * sum(share.values())) \
                    or m in self.locked_labels or int(lab[c]) in self.locked_labels:
                continue
            same = [j for j, _ in nbs if lab[j] == lab[c]]
            if len(same) > 1:                                   # local connectivity guard
                ring = {j for j, _ in nbs}
                seen, st = {same[0]}, [same[0]]
                while st:
                    x = st.pop()
                    for y in self.nbl[x]:
                        if y in ring and lab[y] == lab[c] and y not in seen:
                            seen.add(y)
                            st.append(y)
                if len(seen) != len(same):
                    continue
            lab[c] = m

    def _rings(self, c, inset, radius):
        """Cells within `radius` rings of c (inside the territory-bearing land), with their ring number."""
        seen = {c: 0}
        frontier = [c]
        for r in range(1, radius + 1):
            nxt = []
            for x in frontier:
                for j in self.nbl[x]:
                    if inset[j] and j not in seen:
                        seen[j] = r
                        nxt.append(j)
            frontier = nxt
        return seen

    def _wide_majority(self, lab, cells, protected, inset):
        """2-ring mode filter: a cell whose label is a clear minority in its wider neighborhood joins the dominant one."""
        for c in cells.tolist():
            own = int(lab[c])
            if c in protected or own in self.locked_labels:
                continue
            rings = self._rings(c, inset, 2)
            share: dict[int, float] = {}
            for j, r in rings.items():
                if j != c:
                    share[int(lab[j])] = share.get(int(lab[j]), 0.0) + (1.0 if r == 1 else 0.5)
            tot = sum(share.values())
            if tot <= 0:
                continue
            others = {k: v for k, v in share.items() if k != own and k not in self.locked_labels}
            if not others:
                continue
            m = max(others.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if share.get(own, 0.0) > 0.35 * tot or share[m] < 0.55 * tot:
                continue
            same = [j for j in self.nbl[c] if inset[j] and lab[j] == own]
            if len(same) > 1:                                    # keep the territory connected around this cell
                ring = {j for j in self.nbl[c] if inset[j]}
                seen, st = {same[0]}, [same[0]]
                while st:
                    x = st.pop()
                    for y in self.nbl[x]:
                        if y in ring and lab[y] == own and y not in seen:
                            seen.add(y)
                            st.append(y)
                if len(seen) != len(same):
                    continue
            lab[c] = m

    def _open(self, lab, cells, protected, inset):
        """Morphological opening: land of a territory that is only one or two cells wide (tentacles, thin necks) goes to the
        neighbor it touches most. Territories too small or thin to have a core are left alone."""
        mesh = self.mesh
        for L in sorted({int(x) for x in lab[cells]} - self.locked_labels):
            members = [c for c in cells.tolist() if lab[c] == L]
            member_set = set(members)
            R = int(self.T["opening_radius"])
            core = {c for c in members if all(lab[j] == L for j in self._rings(c, inset, R))}
            if len(core) < 3:
                continue
            keep = set(core)
            for c in core:
                keep.update(j for j in self._rings(c, inset, R) if j in member_set)
            thin = [c for c in members if c not in keep and c not in protected]
            if len(thin) > 0.3 * len(members):          # mostly thin already (a river valley, a strip): opening would dissolve it
                continue
            for c in thin:
                share: dict[int, float] = {}
                for j, ln in zip(self.nbl[c], mesh.neighbor_lengths(c).tolist()):
                    if inset[j] and lab[j] != L and int(lab[j]) not in self.locked_labels:
                        share[int(lab[j])] = share.get(int(lab[j]), 0.0) + ln
                if share:
                    lab[c] = max(share.items(), key=lambda kv: (kv[1], -kv[0]))[0]

    def _snap(self, lab, cells, protected, inset):
        """Move borders onto rivers and ridges: flip a cell when that puts more barrier (and less open ground) on the border."""
        mesh, ptr = self.mesh, self.ptr
        for c in cells.tolist():
            if c in protected:
                continue
            own = lab[c]
            if int(own) in self.locked_labels:
                continue
            ks = [k for k in range(ptr[c], ptr[c + 1]) if inset[self.idx[k]]]
            cand = {int(lab[self.idx[k]]) for k in ks} - {int(own)} - self.locked_labels
            best, best_gain = None, 1e-9
            for m in cand:
                gain = 0.0
                for k in ks:
                    j = self.idx[k]
                    w = (2.0 * self.barrier[k] - 1.0) * mesh.nbr_len[k]
                    if lab[j] == own:
                        gain += w            # becomes a border edge
                    elif lab[j] == m:
                        gain -= w            # stops being a border edge
                if gain > best_gain:
                    best, best_gain = m, gain
            if best is None:
                continue
            same = [self.idx[k] for k in ks if lab[self.idx[k]] == own]
            if len(same) == len(ks) or not any(lab[self.idx[k]] == best for k in ks):
                continue
            if len(same) > 1:
                ring = {self.idx[k] for k in ks}
                seen, st = {same[0]}, [same[0]]
                while st:
                    x = st.pop()
                    for y in self.nbl[x]:
                        if y in ring and lab[y] == own and y not in seen:
                            seen.add(y)
                            st.append(y)
                if len(seen) != len(same):
                    continue
            lab[c] = best

    def fix_connectivity(self, lab: np.ndarray, cells: np.ndarray, seats: dict[int, int]) -> np.ndarray:
        """Each territory is connected inside every land component; stray pieces and holes are absorbed."""
        lab = lab.copy()
        mesh = self.mesh
        inset = np.zeros(mesh.n_cells, dtype=bool)
        inset[cells] = True
        for _ in range(6):
            changed = False
            for L in sorted({int(x) for x in lab[cells]}):
                members = [c for c in cells.tolist() if lab[c] == L]
                seen, comps = set(), []
                for c in members:
                    if c in seen:
                        continue
                    comp, dq = [c], deque([c])
                    seen.add(c)
                    while dq:
                        x = dq.popleft()
                        for j in self.nbl[x]:
                            if inset[j] and lab[j] == L and j not in seen:
                                seen.add(j)
                                comp.append(j)
                                dq.append(j)
                    comps.append(comp)
                if len(comps) <= 1 or L in self.locked_labels:
                    continue
                seat = seats.get(L)
                comps.sort(key=lambda cp: (seat not in cp, -len(cp)))
                keep_comp = set(comps[0])
                for cp in comps[1:]:
                    border: dict[int, float] = {}
                    for c in cp:
                        for j, ln in zip(self.nbl[c], mesh.neighbor_lengths(c).tolist()):
                            if inset[j] and lab[j] != L:
                                border[int(lab[j])] = border.get(int(lab[j]), 0.0) + ln
                    border = {k: v for k, v in border.items() if k not in self.locked_labels}
                    if border:                                      # only pieces touching another (unlocked) territory are absorbed
                        tgt = max(border.items(), key=lambda kv: kv[1])[0]
                        for c in cp:
                            lab[c] = tgt
                        changed = True
            if not changed:
                break
        return lab

    def draw_budgets(self, k: int, lo_pct: float, hi_pct: float, total_cells: int, land_total: int) -> np.ndarray:
        sigma = float(self.T["budget_sigma"])
        mid = np.sqrt(lo_pct * hi_pct)
        pct = np.clip(np.exp(self.rng.normal(np.log(mid), sigma, k)), lo_pct, hi_pct)
        return pct / pct.sum() * total_cells

    # ---- one level
    def partition(self, cells: np.ndarray, k: int, lo_pct: float, hi_pct: float, land_total: int,
                  forced_seeds=(), locked: dict[int, np.ndarray] | None = None, boost=None):
        T = self.T
        cells = np.asarray(cells)
        k = max(1, min(k, len(cells)))
        locked = locked or {}
        fixed_mask = np.zeros(self.mesh.n_cells, dtype=bool)
        for cs in locked.values():
            fixed_mask[cs] = True
        free = cells[~fixed_mask[cells]]
        n_free_labels = k - len(locked)
        seats: dict[int, int] = {}
        lab = -np.ones(self.mesh.n_cells, dtype=np.int64)
        labels_locked = {}
        next_label = 0
        for rid, cs in locked.items():
            lab[cs] = next_label
            labels_locked[rid] = next_label
            next_label += 1
        self.locked_labels = set(labels_locked.values())
        info = {"iterations": 0, "max_error": 0.0, "budgets": []}
        if n_free_labels > 0 and len(free):
            spacing = float(T["seed_spacing_cells"])
            spacing = min(spacing, 0.8 * np.sqrt(len(free) / max(n_free_labels, 1)))
            # islets too small to be a territory of their own never receive a seed: they attach to a neighbor later
            fmask = np.zeros(self.mesh.n_cells, dtype=bool)
            fmask[free] = True
            fcomp, fsizes = _components(adjacency_matrix(self.mesh), fmask)
            big_enough = np.where(fmask, fsizes[np.maximum(fcomp, 0)] >= 0.35 * len(free) / max(n_free_labels, 1), True)
            seed_boost = (np.ones(self.mesh.n_cells) if boost is None else boost) * np.where(big_enough, 1.0, 0.0)
            if not (seed_boost[free] > 0).any():
                seed_boost = np.ones(self.mesh.n_cells) if boost is None else boost
            seeds = self.pick_seeds(free, n_free_labels, spacing, forced_seeds, seed_boost)
            budgets = self.draw_budgets(len(seeds), lo_pct, hi_pct, len(free), land_total)
            # a seed can only claim the land component it sits on: rescale budgets per component
            mask = np.zeros(self.mesh.n_cells, dtype=bool)
            mask[free] = True
            comp, csizes = _components(adjacency_matrix(self.mesh), mask)
            groups: dict[int, list[int]] = {}
            for i, sd in enumerate(seeds):
                groups.setdefault(int(comp[sd]), []).append(i)
            for cid, members in groups.items():
                budgets[members] = budgets[members] / budgets[members].sum() * csizes[cid]
            sub, err, iters = self.balanced(free, seeds, budgets)
            info.update(iterations=iters, max_error=err, budgets=budgets.tolist())
            for i, s in enumerate(seeds):
                seats[next_label + i] = s
            m = sub >= 0
            lab[np.nonzero(m)[0]] = sub[m] + next_label
            next_label += len(seeds)
        lab, next_label, extra = self.attach_islands(lab, cells, T["island_policy"], next_label)
        for j, s in enumerate(extra):
            seats[next_label - len(extra) + j] = s
        protected = set(seats.values()) | {int(c) for cs in locked.values() for c in cs}
        lab = self.smooth(lab, cells, protected, int(T["smoothing_passes"]))
        lab = self.fix_connectivity(lab, cells, seats)
        return lab, seats, labels_locked, info


def run(world, rng, ctx) -> dict:
    mesh, S = world.mesh, world.settings
    T = S.rules["territory"]
    F = world.fields
    land = F["land"]
    land_cells = np.nonzero(land)[0]
    n_land = len(land_cells)
    fert = fertility_field(world)
    cost, river_edges, barrier = step_costs(world)
    P = Partitioner(world, rng, ctx, fert, cost, barrier)
    territory_f = -np.ones(mesh.n_cells, dtype=np.int32)

    # ---------------- capital anchors (soft bias, hard forces the territory seat)
    boost = np.ones(mesh.n_cells)
    forced, anchor_cells = [], []
    for a in anchors_of(world, "capital_at"):
        cs = resolve_cells(world, a.properties["location"])
        if not len(cs) or not land[cs[0]]:
            ctx["anchors"].append({"id": a.id, "kind": "capital_at", "strength": a.properties["strength"],
                                   "status": "unmet", "reason": "location is not land"})
            continue
        c0 = int(cs[0])
        anchor_cells.append((a, c0))
        if is_hard(a):
            forced.append(c0)
        else:
            d = np.hypot(*(mesh.centroids - mesh.centroids[c0]).T)
            boost *= 1 + 4 * np.exp(-(d / (6 * mesh.spacing)) ** 2)

    # ---------------- locks of previous territories
    snap = ctx.get("snapshot", {})
    locked_territory_cells = {}
    lock_report = []
    for lid in ctx.get("locks", []):
        s = snap.get(lid)
        if not s or s["entity"].get("type") != "territory":
            continue
        cs = s["cells"][land[s["cells"]]]
        locked_territory_cells[lid] = (cs, s)

    wanted = world.scenario.get("territories")
    k_territory = int(wanted) if wanted else int(rng.integers(T["count"][0], T["count"][1] + 1))
    k_territory = max(k_territory, len(locked_territory_cells) + 1)
    lab, seats, lockmap, info_r = P.partition(
        land_cells, k_territory, T["size_pct"][0], T["size_pct"][1], n_land, forced_seeds=forced,
        locked={lid: v[0] for lid, v in locked_territory_cells.items()}, boost=boost)
    territory_labels = sorted({int(x) for x in lab[land_cells]})
    remap = {l: i for i, l in enumerate(territory_labels)}
    for c in land_cells:
        territory_f[c] = remap[int(lab[c])]
    territory_seat = {remap[l]: seats[l] if l in seats else int(np.nonzero(lab == l)[0][0]) for l in territory_labels}
    for lid, l in lockmap.items():
        cs, s = locked_territory_cells[lid]
        old = len(s["cells"])
        territory_seat[remap[l]] = int(s["seat"]) if s.get("seat") is not None and land[int(s["seat"])] else territory_seat[remap[l]]
        lock_report.append({"id": lid, "status": "honored" if len(cs) == old else "partial",
                            "cells_kept": int(len(cs)), "cells_lost": int(old - len(cs)),
                            "reason": None if len(cs) == old else "part of the territory is no longer land"})
    for lid in [l for l in locked_territory_cells if l not in lockmap]:
        lock_report.append({"id": lid, "status": "unmet", "reason": "no cells left"})

    # ---------------- territory entities
    for r_idx in sorted(territory_seat):
        rid = f"territory_{r_idx:02d}"
        members = np.nonzero(territory_f == r_idx)[0]
        world.regions[rid] = Region(
            id=rid, type="territory", subtype="territory", parent_id=None,
            properties={"seat": int(territory_seat[r_idx])},
            metadata={"stage": "territory", "index": r_idx, "seed_cell": int(territory_seat[r_idx]), "cells": int(len(members)),
                      "locks": [l["id"] for l in lock_report if l["id"] == rid]})
    world.fields["territory"] = coerce("territory", territory_f)

    for a, c0 in anchor_cells:
        r = territory_f[c0]
        seat_ok = territory_seat.get(int(r)) == c0
        ok = seat_ok if is_hard(a) else True
        ctx["anchors"].append({"id": a.id, "kind": "capital_at", "strength": a.properties["strength"],
                               "status": "honored" if ok else "unmet",
                               "reason": None if ok else "seat could not be placed on the requested cell",
                               "territory": f"territory_{int(r):02d}", "is_seat": bool(seat_ok)})
    ctx["lock_report"].extend(lock_report)
    sizes = np.bincount(territory_f[territory_f >= 0])
    return {"territories": len(territory_seat), "territory_balance_error": info_r["max_error"],
            "territory_iterations": info_r["iterations"], "territory_sizes": sizes.tolist(),
            "land_cells": n_land, "river_edges": len(river_edges)}
