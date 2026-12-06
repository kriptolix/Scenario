import json
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from interface.api import create_app
from tests.conftest import ROOT, SMALL, small_settings

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def test_interface_draws_markers_routes_and_every_layer(tmp_path):
    """Executes the real app.js with a fake canvas: catches runtime errors and layers that silently draw nothing."""
    c = TestClient(create_app(small_settings(), tmp_path))
    assert c.post("/api/generate", json={"scenario": SMALL, "seed": 3}).status_code == 200
    assert c.post("/api/finalize", json={"confirm": True}).status_code == 200
    assert c.post("/api/narrative/names").status_code == 200
    data = {}
    for u in ["/api/mesh", "/api/world", "/api/entities", "/api/scenarios", "/api/saves"] + [
            f"/api/layers/{n}" for n in ["land", "relief", "temperature", "precipitation", "hydrology", "biome", "resources",
                                         "regions", "territory", "borders", "settlements", "routes"]]:
        data[u] = c.get(u).json()
    ids = {}
    for e in data["/api/entities"]:
        ids.setdefault(e["type"], e["id"])
    ids = list(ids.values()) + ["cell_100"]
    for i in ids:
        data[f"/api/entities/{i}"] = c.get(f"/api/entities/{i}").json()
        data[f"/api/entities/{i}/context"] = c.get(f"/api/entities/{i}/context").json()
    (tmp_path / "data.json").write_text(json.dumps(data))
    (tmp_path / "ids.json").write_text(json.dumps(ids))
    out = subprocess.run(["node", str(ROOT / "tools" / "ui_smoke.js")], env={"UI_DATA_DIR": str(tmp_path), "PATH": "/usr/bin:/usr/local/bin"},
                         capture_output=True, text=True, timeout=120)
    text = out.stdout + out.stderr
    assert "SMOKE FAIL" not in text and "errors: none" in text, text
    assert "all layers on + entity selection: ok" in text
    n_metro = sum(1 for p in data["/api/layers/settlements"]["settlements"] if p["category"] == "metropolis")
    n_city = sum(1 for p in data["/api/layers/settlements"]["settlements"] if p["category"] == "city")
    assert n_metro > 0 and n_city > 0
    initial = {k: int(v) for k, v in (kv.split("=") for kv in text.split("MARKERS_INITIAL ")[1].split("\n")[0].split())}
    assert initial["circles"] >= n_metro and initial["squares"] >= n_city      # markers reach the canvas with the default layers
