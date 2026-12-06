"""Layer 5: biomes through the coherence solver (spec 10.6)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from core.config import RELIEF_ORDER
from core.solver.collapse import CoherenceSolver
from core.solver.constraints import Binary
from core.solver.domain import masks_from_weights
from models.biome import biome_properties
from models.field import coerce
from models.region import Region
from models.world import World

NAME = "biome"


def _membership(x, lo, hi, softness):
    width = max(float(hi - lo), 1e-6)
    out = np.maximum(np.maximum(lo - x, x - hi), 0.0)
    return np.clip(1.0 - out / (softness * width), 0.0, 1.0)


def suitability(world: World, cells: np.ndarray):
    """Per-cell, per-biome suitability (product of axis memberships). Returns (suit, soft, flag_match)."""
    S = world.settings
    nd = S.niche_doc
    soft = float(nd["softness"])
    K = S.K
    F = world.fields
    temp, precip = F["temp_mean_c"][cells], F["precip_mm"][cells]
    dry, wet = F["dry_months"][cells].astype(float), F["wetness"][cells]
    coast = F["coast_distance_km"][cells]
    rcls, slope = F["relief_class"][cells], F["slope"][cells]
    regime = F["rain_regime"][cells]
    volc, endo = F["volcanic"][cells], F["endorheic"][cells]
    suit = np.ones((len(cells), K))
    cont = np.ones((len(cells), K))              # continuous axes only (used to rank when a domain is empty)
    flag = np.zeros((len(cells), K), dtype=bool)
    reg_names = world.field_enums.get("rain_regime", [])
    for k, bid in enumerate(S.biome_ids):
        nc = nd["niches"][bid]
        for axis, arr in (("temp", temp), ("precip", precip), ("dry_months", dry), ("wetness", wet), ("coast_km", coast)):
            if axis in nc:
                m = _membership(arr, nc[axis][0], nc[axis][1], soft)
                suit[:, k] *= m
                cont[:, k] *= m
        if "relief" in nc:
            suit[:, k] *= np.isin(rcls, [RELIEF_ORDER.index(r) for r in nc["relief"]])
        if "rain_regime" in nc:
            suit[:, k] *= regime == reg_names.index(nc["rain_regime"])
        if "max_slope" in nc:
            suit[:, k] *= slope <= nc["max_slope"]
        if nc.get("volcanic"):
            suit[:, k] *= volc
            flag[:, k] = volc
        if nc.get("endorheic"):
            suit[:, k] *= endo
            flag[:, k] = endo
    return suit, cont, flag


def _domains(suit, cont, min_suit, prior, allow_mask=None):
    """Candidate masks; an empty domain keeps the two best biomes (logged by the caller)."""
    w = suit.copy()
    if allow_mask is not None:
        w = w * allow_mask
    masks = masks_from_weights(w, min_suit - 1e-12)
    empty = [i for i, m in enumerate(masks) if m == 0]
    for i in empty:
        rank = suit[i] + 1e-3 * cont[i] + 1e-6 * prior
        top = np.argsort(-rank, kind="stable")[:2]
        masks[i] = sum(1 << int(t) for t in top)
    return masks, empty


def _components(n, rows, cols, mask_nodes):
    sub = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    k, lab = connected_components(sub, directed=False)
    return lab


def run(world: World, rng, ctx) -> dict:
    mesh, S = world.mesh, world.settings
    R, SV = S.rules["biome"], S.rules["solver"]
    F = world.fields
    land = F["land"]
    lake = F["lake"]
    var_mask = land & (lake < 0)
    cells = np.nonzero(var_mask)[0]
    nv = len(cells)
    K = S.K
    cell_to_var = -np.ones(mesh.n_cells, dtype=np.int64)
    cell_to_var[cells] = np.arange(nv)
    nbr_all = mesh.neighbor_lists()
    nbrs = [[int(cell_to_var[j]) for j in nbr_all[c] if cell_to_var[j] >= 0] for c in cells.tolist()]
    coastal = np.array([any(not land[j] for j in nbr_all[c]) for c in cells.tolist()], dtype=bool)

    suit, cont, flag = suitability(world, cells)
    min_suit = S.min_suitability
    # coastal cells may not host biomes that never touch the sea
    suit = suit * np.where(coastal[:, None], (S.ocean_affinity > 0)[None, :], True)
    prior = S.prior
    boost = np.where(flag, float(R["flag_prior_boost"]), 1.0)
    base_w = prior[None, :] * suit * boost
    init_masks, empty = _domains(suit, cont, min_suit, prior)
    base_w = np.where(base_w <= 0, 1e-6 * prior[None, :], base_w)      # keeps fallback domains drawable
    binary = Binary(S.compat, S.contact_weight)

    scale = (100.0 / K) if R["transition_scale"] == "auto" else float(R["transition_scale"])
    LW = np.log(np.maximum(S.contact_weight / scale, 1e-3))
    np.fill_diagonal(LW, 0.0)
    cohesion = float(R["cohesion"])
    sea_factor = np.minimum(1.0, S.ocean_affinity / float(R["ocean_reference_weight"]))
    ln_coh = np.log(cohesion)

    def weight_fn(v, vals):
        cnt = np.bincount(vals, minlength=K).astype(float)
        diff = len(vals) - cnt
        mean_ln = (LW @ cnt) / np.maximum(diff, 1.0)
        fac = np.exp(ln_coh * cnt + np.where(diff > 0, mean_ln, 0.0))
        if coastal[v]:
            fac = fac * sea_factor
        return fac

    # ---------------------------------------------------------------- coarse stage (macro-cells)
    side = np.sqrt(float(R["macro_cell_size"]) * mesh.mean_cell_area)
    C = mesh.centroids[cells]
    gx, gy = np.floor(C[:, 0] / side).astype(int), np.floor(C[:, 1] / side).astype(int)
    key = gx * 100003 + gy
    uniq, macro_of = np.unique(key, return_inverse=True)
    macro_of = macro_of.reshape(-1)
    nm = len(uniq)
    macro_nb = [set() for _ in range(nm)]
    for v in range(nv):
        for u in nbrs[v]:
            if macro_of[u] != macro_of[v]:
                macro_nb[macro_of[v]].add(int(macro_of[u]))
    cnt_m = np.bincount(macro_of, minlength=nm).astype(float)
    m_suit = np.zeros((nm, K))
    np.add.at(m_suit, macro_of, suit)
    m_suit /= cnt_m[:, None]
    m_cont = np.ones_like(m_suit)
    m_flagw = np.zeros((nm, K))
    np.add.at(m_flagw, macro_of, flag.astype(float))
    m_boost = np.where(m_flagw / cnt_m[:, None] > 0.3, float(R["flag_prior_boost"]), 1.0)
    m_masks, _ = _domains(m_suit, m_cont, min_suit, prior)
    m_w = np.maximum(prior[None, :] * m_suit * m_boost, 1e-6)
    msolver = CoherenceSolver([sorted(s) for s in macro_nb], m_masks, m_w, binary, rng, noise=float(SV["noise"]),
                              window_radius=int(SV["window_radius"]), max_window_retries=int(SV["max_window_retries"]),
                              contingency=SV["contingency"])
    m_val = msolver.solve()
    allowed_bits = np.zeros((nm, K), dtype=bool)
    for m in range(nm):
        allowed_bits[m, m_val[m]] = True
        for u in macro_nb[m]:
            allowed_bits[m, m_val[u]] = True
    fine_allow = allowed_bits[macro_of]
    fine_masks, _ = _domains(suit, cont, min_suit, prior, allow_mask=fine_allow)
    macro_fallbacks = 0
    for v in range(nv):                           # macro restriction that empties a domain is dropped (logged)
        if not (suit[v] * fine_allow[v] > min_suit - 1e-12).any():
            fine_masks[v] = init_masks[v]
            macro_fallbacks += 1

    # ---------------------------------------------------------------- fine stage
    solver = CoherenceSolver(nbrs, fine_masks, base_w, binary, rng, noise=float(SV["noise"]),
                             window_radius=int(SV["window_radius"]), max_window_retries=int(SV["max_window_retries"]),
                             contingency=SV["contingency"], weight_fn=weight_fn, labels=cells.tolist())
    # locks: keep the locked biome regions where constraints allow
    lock_report, frozen = [], np.zeros(nv, dtype=bool)
    for lid in ctx.get("locks", []):
        snap = ctx["snapshot"].get(lid)
        reg = world.regions.get(lid)
        if snap is None or snap.get("entity", {}).get("type") != "biome":
            continue
        bid = snap["entity"]["subtype"]
        k = S.biome_index.get(bid)
        kept = lost = 0
        for c in snap["cells"].tolist():
            v = int(cell_to_var[c])
            if v >= 0 and k is not None and solver.fix(v, k):
                kept += 1
                frozen[v] = True
            else:
                lost += 1
        lock_report.append({"id": lid, "status": "honored" if lost == 0 else ("partial" if kept else "unmet"),
                            "cells_kept": kept, "cells_lost": lost,
                            "reason": None if lost == 0 else "terrain or climate no longer supports the biome there"})
    values = solver.solve()
    solver_violations = solver.violations()

    # ---------------------------------------------------------------- cleanup
    lab = values.copy()
    pair_len = {}
    for v in range(nv):
        c = int(cells[v])
        for u, ln in zip(mesh.neighbors(c).tolist(), mesh.neighbor_lengths(c).tolist()):
            if cell_to_var[u] >= 0:
                pair_len[(v, int(cell_to_var[u]))] = ln
    nb_len = [[(u, pair_len[(v, u)]) for u in nbrs[v]] for v in range(nv)]
    compat = S.compat
    niche_biomes = {S.biome_index[b] for b in R["niche_enclave_biomes"] if b in S.biome_index}
    min_reg = int(R["min_region_cells"])

    def comps():
        rows, cols = [], []
        for v in range(nv):
            for u in nbrs[v]:
                if lab[u] == lab[v]:
                    rows.append(v)
                    cols.append(u)
        return _components(nv, np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), None)

    merged = 0
    for _ in range(4):
        cl = comps()
        sizes = np.bincount(cl)
        changed = False
        for ci in np.nonzero(sizes < min_reg)[0].tolist():
            members = np.nonzero(cl == ci)[0]
            if frozen[members].any():
                continue
            b0 = int(lab[members[0]])
            if b0 in niche_biomes and suit[members, b0].mean() >= 0.5:
                continue
            border: dict[int, float] = {}
            for v in members.tolist():
                for u, ln in nb_len[v]:
                    if lab[u] != b0:
                        border[int(lab[u])] = border.get(int(lab[u]), 0.0) + ln
            if not border:
                continue
            neigh = list(border)
            options = []
            for b in neigh:
                ok = all(compat[b, x] for x in neigh if x != b)
                ok &= bool(not coastal[members].any() or S.ocean_affinity[b] > 0)
                options.append((not ok, -border[b], b))
            options.sort()
            if options[0][0]:
                continue
            lab[members] = options[0][2]
            merged += 1
            changed = True
        if not changed:
            break

    def locally_connected(v, old):
        same = [u for u in nbrs[v] if lab[u] == old]
        if len(same) <= 1:
            return True
        ring = set(nbrs[v])
        seen, stack = {same[0]}, [same[0]]
        while stack:
            x = stack.pop()
            for y in nbrs[x]:
                if y in ring and lab[y] == old and y not in seen:
                    seen.add(y)
                    stack.append(y)
        return len(seen) == len(same)

    flips = 0
    majority = float(R["smoothing_majority"])
    for _ in range(int(R["smoothing_passes"])):
        for v in range(nv):
            if frozen[v] or not nb_len[v]:
                continue
            tot = sum(ln for _, ln in nb_len[v])
            share: dict[int, float] = {}
            for u, ln in nb_len[v]:
                share[int(lab[u])] = share.get(int(lab[u]), 0.0) + ln
            m, s = max(share.items(), key=lambda kv: (kv[1], -kv[0]))
            if m == lab[v] or s / tot < majority or suit[v, m] < min_suit:
                continue
            if coastal[v] and S.ocean_affinity[m] <= 0:
                continue
            if not all(compat[m, int(lab[u])] for u in nbrs[v]):
                continue
            if not locally_connected(v, int(lab[v])):
                continue
            lab[v] = m
            flips += 1

    # ---------------------------------------------------------------- regions
    cl = comps()
    n_comp = int(cl.max()) + 1 if nv else 0
    first = {}
    for v in range(nv):
        first.setdefault(int(cl[v]), int(cells[v]))
    order = sorted(range(n_comp), key=lambda c: first[c])
    bio_field = -np.ones(mesh.n_cells, dtype=np.int32)
    for idx, comp in enumerate(order):
        members = np.nonzero(cl == comp)[0]
        bid = S.biome_ids[int(lab[members[0]])]
        mc = cells[members]
        bio_field[mc] = idx
        cen = mesh.centroids[mc].mean(axis=0)
        seed_cell = int(mc[np.argmin(np.hypot(*(mesh.centroids[mc] - cen).T))])
        rid = f"biome_{idx:03d}"
        world.regions[rid] = Region(
            id=rid, type="biome", subtype=bid, properties=biome_properties(S, bid),
            metadata={"stage": "biome", "index": idx, "seed_cell": seed_cell, "cells": int(len(mc)),
                      "min_suitability": float(suit[members, int(lab[members[0]])].min()),
                      "solver_notes": []})
    world.fields["biome"] = coerce("biome", bio_field)

    # final verification
    contact_violations = 0
    for v in range(nv):
        for u in nbrs[v]:
            if u > v and not compat[lab[v], lab[u]]:
                contact_violations += 1
    coast_violations = int(sum(1 for v in range(nv) if coastal[v] and S.ocean_affinity[lab[v]] <= 0))
    low_suit = int((suit[np.arange(nv), lab] < min_suit - 1e-9).sum())
    for lk in lock_report:
        pass
    ctx["lock_report"].extend(lock_report)
    counts = {S.biome_ids[k]: int((lab == k).sum()) for k in range(K) if (lab == k).any()}
    return {"cells": nv, "regions": n_comp, "empty_domains": len(empty), "macro_cells": nm,
            "macro_fallbacks": macro_fallbacks, "macro_solver": msolver.stats.to_dict() | {"events": []},
            "solver": solver.stats.to_dict(), "solver_violations": solver_violations,
            "contact_violations": contact_violations, "coast_violations": coast_violations,
            "below_min_suitability": low_suit, "merged_components": merged, "smoothing_flips": flips,
            "biome_cells": counts}
