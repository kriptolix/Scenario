"""ONE-TIME import of the name-origin catalogue from tools/name_origins_table.txt.

It writes data/narrative/name_origins.yaml (English) and data/i18n/pt-BR/name_origins.yaml (translation). After the import the YAML files
are the source of truth: edit them by hand. To protect those edits this script refuses to overwrite existing files unless --force is given.

Table columns: id | for (T R S O) | needs | boost | sea | weight | pt-BR | English
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TYPES = {"T": "territory", "R": "region", "S": "settlement", "O": "route"}
TAGS = {"supernatural": ["magic"]}                      # whole categories that are off unless the setting enables the tag

HEADER = """\
# Name-origin catalogue (English, canonical). This file is the source of truth: edit it by hand.
# Full reference: docs/NARRATIVE_DATA.md. Check your edits with:  python main.py check
#
# Every entry under `items:` has these keys (only id, category and text are required):
#   id        unique and permanent: translations are keyed by it, so never rename it after publishing
#   category  one of the keys under `categories:`
#   text      the origin, written as a sentence
#   for       entity types it can name: territory, region, settlement, route. Default: the category's `for`
#   needs     requirements that must ALL hold (the vocabulary is in docs/NARRATIVE_DATA.md). The first one that points at
#             something concrete (a river, a mountain...) supplies the reference stored with the name. Default: none
#   boost     "condition*factor" entries; each multiplies the odds when its condition holds. Default: none
#   weight    base odds of this origin. Default: 1.0
#   sea       true = may also name sea routes. Default: false
#   tags      extra content tags (a tag is off unless the setting enables it, see narrative_rules.yaml). Default: none
#
# YAML note: `{a: 1, b: 2}` and the indented `a: 1` / `b: 2` form mean exactly the same thing. This file uses the indented form.
"""


def parse(table: Path):
    cats, items, cur = {}, [], None
    for line in table.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("@"):
            cid, pt, en, default = [x.strip() for x in line[1:].split("|")]
            cur = cid
            cats[cid] = {"pt": pt, "en": en, "for": [TYPES[c] for c in default]}
            continue
        f = line.split("|")
        if len(f) != 8:
            raise SystemExit(f"bad row (expected 8 columns): {line[:60]}")
        iid, for_, needs, boost, sea, weight, pt, en = [x.strip() for x in f]
        it = {"id": iid, "category": cur, "text": en, "_pt": pt}
        if for_:
            it["for"] = [TYPES[c] for c in for_]
        if needs:
            it["needs"] = [n.strip() for n in needs.split(",")]
        if boost:
            it["boost"] = [b.strip() for b in boost.split(",")]
        if sea == "s":
            it["sea"] = True
        if weight:
            it["weight"] = float(weight)
        items.append(it)
    return cats, items


def emit_en(cats, items) -> str:
    out = [HEADER, "version: 1", "", "categories:"]
    for cid, c in cats.items():
        out += [f"  {cid}:", f"    name: {json.dumps(c['en'], ensure_ascii=False)}", f"    for: [{', '.join(c['for'])}]"]
        if cid in TAGS:
            out.append(f"    tags: [{', '.join(TAGS[cid])}]")
    out += ["", "items:"]
    current = None
    for it in items:
        if it["category"] != current:
            current = it["category"]
            out += ["", f"  # ---- {cats[current]['en']} " + "-" * max(4, 60 - len(cats[current]["en"]))]
        out += [f"  - id: {it['id']}", f"    category: {it['category']}", f"    text: {json.dumps(it['text'], ensure_ascii=False)}"]
        if "for" in it:
            out.append(f"    for: [{', '.join(it['for'])}]")
        if "needs" in it:
            out.append(f"    needs: [{', '.join(it['needs'])}]")
        if "boost" in it:
            out.append(f"    boost: [{', '.join(it['boost'])}]")
        if it.get("sea"):
            out.append("    sea: true")
        if "weight" in it:
            out.append(f"    weight: {it['weight']}")
    return "\n".join(out) + "\n"


def main():
    force = "--force" in sys.argv
    cats, items = parse(ROOT / "tools" / "name_origins_table.txt")
    out_en = ROOT / "data" / "narrative" / "name_origins.yaml"
    out_pt = ROOT / "data" / "i18n" / "pt-BR" / "name_origins.yaml"
    for p in (out_en, out_pt):
        if p.exists() and not force:
            raise SystemExit(f"{p.relative_to(ROOT)} already exists and may contain your edits; use --force to overwrite it")
    out_en.parent.mkdir(parents=True, exist_ok=True)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    out_en.write_text(emit_en(cats, items), encoding="utf-8")
    pt = {"locale": "pt-BR", "note": "Translation of data/narrative/name_origins.yaml (same ids). Merged over the English file when the language is selected.",
          "categories": {cid: c["pt"] for cid, c in cats.items()}, "items": {it["id"]: it["_pt"] for it in items}}
    out_pt.write_text(yaml.safe_dump(pt, allow_unicode=True, sort_keys=False, width=200, default_flow_style=False), encoding="utf-8")
    print(f"{len(items)} origins, {len(cats)} categories")


if __name__ == "__main__":
    main()
