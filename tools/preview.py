"""Quick PNG preview of a world layer (debugging aid, independent of the web interface)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _hex(c: str):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def render(world, layer: str = "biome", scale: float = 0.7, path: str = "preview.png", rivers: bool = True):
    mesh = world.mesh
    W, H = mesh.bounds
    img = Image.new("RGB", (int(W * scale), int(H * scale)), (18, 32, 60))
    d = ImageDraw.Draw(img)
    land = world.f("land")
    colors = None
    if layer == "biome" and "biome" in world.fields:
        tbl = {r.metadata["index"]: _hex(r.properties["color"]) for r in world.regions_of("biome")}
        colors = [tbl.get(int(b), (60, 80, 120)) if land[i] else (18, 32, 60) for i, b in enumerate(world.f("biome"))]
        for i in np.nonzero(land & (world.f("biome") < 0))[0]:
            colors[i] = (70, 130, 200)
    elif layer == "relief":
        e = world.f("elevation_m")
        colors = []
        for i in range(mesh.n_cells):
            if not land[i]:
                colors.append((18, 32, 60))
            else:
                t = min(max(e[i] / 2500, 0), 1)
                colors.append((int(70 + 170 * t), int(150 + 60 * (1 - abs(t - .4))), int(70 + 150 * t * t)))
    elif layer in ("territory", "region"):
        fld = world.f(layer)
        rng = np.random.default_rng(5)
        pal = {k: tuple(int(x) for x in rng.integers(60, 235, 3)) for k in np.unique(fld)}
        colors = [pal[int(fld[i])] if land[i] else (18, 32, 60) for i in range(mesh.n_cells)]
    elif layer == "precip":
        p = world.f("precip_mm")
        colors = [(int(230 - 200 * min(p[i] / 2000, 1)), int(230 - 120 * min(p[i] / 2000, 1)), 255) if land[i] else (18, 32, 60) for i in range(mesh.n_cells)]
    elif layer == "temp":
        t = world.f("temp_mean_c")
        colors = [(int(255 * min(max((t[i] + 10) / 35, 0), 1)), 90, int(255 * (1 - min(max((t[i] + 10) / 35, 0), 1)))) if land[i] else (18, 32, 60) for i in range(mesh.n_cells)]
    else:
        colors = [(120, 170, 100) if land[i] else (18, 32, 60) for i in range(mesh.n_cells)]
    if "lake" in world.fields:
        lk = world.f("lake")
        colors = [(70, 130, 200) if lk[i] >= 0 else colors[i] for i in range(mesh.n_cells)]
    for i, ring in enumerate(mesh.cells):
        d.polygon([tuple(p) for p in (mesh.vertices[ring] * scale)], fill=colors[i])
    if layer in ("territory", "region") or True:
        pass
    if rivers:
        for f in world.features.values():
            for e, o in zip(f.properties["edges"], f.properties["order"]):
                a, b = mesh.edges[e, 0], mesh.edges[e, 1]
                d.line([tuple(mesh.vertices[a] * scale), tuple(mesh.vertices[b] * scale)], fill=(40, 90, 200), width=1 + o)
    img.save(path)
    return path


if __name__ == "__main__":
    from core.config import load_settings
    from core.pipeline import generate_world
    scen = sys.argv[1] if len(sys.argv) > 1 else "japan_like"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    layer = sys.argv[3] if len(sys.argv) > 3 else "biome"
    w, rep = generate_world(load_settings(), scen, seed)
    print(render(w, layer, path=f"preview_{scen}_{seed}_{layer}.png"))
