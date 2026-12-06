"""Validation of the narrative tables (all problems reported together, like the rest of the configuration)."""
from __future__ import annotations

ENTITY_TYPES = ("territory", "region", "settlement", "route")


def validate_narrative(narr: dict) -> list[str]:
    from core.narrative.requirements import REG
    P: list[str] = []
    rules, doc = narr.get("rules") or {}, narr.get("name_origins") or {}
    for sec in ("tags", "entity_types", "influence", "thresholds", "category_weights", "diversity", "reference_choice", "fauna", "biome_groups", "landmarks"):
        if sec not in rules:
            P.append(f"narrative_rules.yaml: missing section '{sec}'")
    if P:
        return P
    cats = doc.get("categories") or {}
    items = doc.get("items") or []
    if not cats or not items:
        return ["name_origins.yaml: needs 'categories' and 'items'"]
    for t in ENTITY_TYPES:
        if t not in rules["influence"]:
            P.append(f"narrative_rules.yaml: influence has no entry for '{t}'")
        weights = rules["category_weights"].get(t)
        if weights is None:
            P.append(f"narrative_rules.yaml: category_weights has no entry for '{t}'")
            continue
        for c in cats:
            if c not in weights:
                P.append(f"narrative_rules.yaml: category_weights.{t} has no weight for category '{c}'")
    for cid, c in cats.items():
        for t in c.get("for", []):
            if t not in ENTITY_TYPES:
                P.append(f"name_origins.yaml: category '{cid}' lists unknown entity type '{t}'")
        for tag in c.get("tags", []):
            if tag not in rules["tags"]:
                P.append(f"name_origins.yaml: category '{cid}' uses undeclared tag '{tag}'")
    seen = set()
    for it in items:
        iid = it.get("id")
        if not iid or iid in seen:
            P.append(f"name_origins.yaml: missing or duplicate id '{iid}'")
        seen.add(iid)
        if it.get("category") not in cats:
            P.append(f"name_origins.yaml: '{iid}' has unknown category '{it.get('category')}'")
        if not it.get("text"):
            P.append(f"name_origins.yaml: '{iid}' has no text")
        for t in it.get("for", []):
            if t not in ENTITY_TYPES:
                P.append(f"name_origins.yaml: '{iid}' lists unknown entity type '{t}'")
        for n in it.get("needs", []):
            if n not in REG:
                P.append(f"name_origins.yaml: '{iid}' needs unknown requirement '{n}'")
        for b in it.get("boost", []):
            name, _, factor = str(b).partition("*")
            if name not in REG:
                P.append(f"name_origins.yaml: '{iid}' boosts unknown condition '{name}'")
            try:
                float(factor)
            except ValueError:
                P.append(f"name_origins.yaml: '{iid}' boost '{b}' must look like 'condition*factor'")
        for tag in it.get("tags", []):
            if tag not in rules["tags"]:
                P.append(f"name_origins.yaml: '{iid}' uses undeclared tag '{tag}'")
        if it.get("weight") is not None and not (isinstance(it["weight"], (int, float)) and it["weight"] > 0):
            P.append(f"name_origins.yaml: '{iid}' weight must be positive")
    return P
