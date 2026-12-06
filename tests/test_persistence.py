import copy
import gzip
import json

import numpy as np
import pytest

from models.region import Region
from persistence import migrations
from persistence.loader import LoadError, load_world, read_document, world_from_dict
from persistence.serializer import save_world, world_to_dict


@pytest.fixture()
def saved(world, tmp_path):
    p = save_world(world, tmp_path / "w.json.gz")
    return p


def test_round_trip_is_exact(world, saved, tmp_path):
    w2 = load_world(saved)
    assert world_to_dict(world) == world_to_dict(w2)
    for k, v in world.fields.items():
        assert np.array_equal(v, w2.fields[k]) and v.dtype == w2.fields[k].dtype
    assert np.array_equal(world.mesh.vertices, w2.mesh.vertices)
    p2 = save_world(w2, tmp_path / "w2.json.gz")
    assert gzip.decompress(saved.read_bytes()) == gzip.decompress(p2.read_bytes())


def test_plain_json_also_works(world, tmp_path):
    p = save_world(world, tmp_path / "w.json", compress=False)
    from models.world import SCHEMA_VERSION
    assert json.loads(p.read_text())["schema_version"] == SCHEMA_VERSION
    assert world_to_dict(load_world(p)) == world_to_dict(world)


def test_atomic_write_leaves_no_temp_files(world, tmp_path):
    save_world(world, tmp_path / "a.json.gz")
    assert [p.name for p in tmp_path.iterdir()] == ["a.json.gz"]


def test_loaded_world_is_not_spuriously_stale(saved):
    from core.pipeline import Pipeline
    w = load_world(saved)
    assert Pipeline(w).refresh_stale() == []


def test_loaded_world_can_regenerate(saved):
    from core.pipeline import Pipeline
    w = load_world(saved)
    Pipeline(w).run("territory", seed_overrides={"territory": 5})
    assert w.stages["territory"].status == "done"


def test_unknown_data_survives(world, tmp_path):
    doc = world_to_dict(world)
    doc["future_section"] = {"x": [1, 2, 3]}
    doc["world"]["future_key"] = "keep"
    doc["mesh"]["future_mesh_key"] = 7
    doc["stages"]["biome"]["future_stage_key"] = {"a": 1}
    rid = next(iter(doc["regions"]))
    doc["regions"][rid]["future_region_key"] = [1]
    doc["fields"]["future_field"] = {"length": len(world.fields["land"]), "dtype": "int16", "kind": "int", "encoding": "rle",
                                     "data": [4, len(world.fields["land"])], "note": "kept"}
    w2 = world_from_dict(doc)
    out = world_to_dict(w2)
    assert out["future_section"] == doc["future_section"]
    assert out["world"]["future_key"] == "keep" and out["mesh"]["future_mesh_key"] == 7
    assert out["stages"]["biome"]["future_stage_key"] == {"a": 1}
    assert out["regions"][rid]["future_region_key"] == [1]
    assert out["fields"]["future_field"]["note"] == "kept"
    assert (w2.fields["future_field"] == 4).all()


def test_stale_status_is_saved(fresh, tmp_path):
    fresh.stages["biome"].status = "stale"
    w2 = load_world(save_world(fresh, tmp_path / "s.json.gz"))
    assert w2.stages["biome"].status == "stale"


# ------------------------------------------------------------------ invalid files
def bad(doc, match):
    with pytest.raises(LoadError, match=match):
        world_from_dict(doc)


def test_rejects_invalid_files(world, tmp_path):
    doc = world_to_dict(world)
    d = copy.deepcopy(doc); del d["mesh"]; bad(d, "missing required section 'mesh'")
    d = copy.deepcopy(doc); d["fields"]["land"]["length"] = 3; bad(d, "length")
    d = copy.deepcopy(doc); d["fields"]["biome"]["data"] = [999, d["fields"]["biome"]["length"]]; bad(d, "does not exist")
    d = copy.deepcopy(doc); k = next(iter(d["regions"])); d["regions"][k]["id"] = "other"; bad(d, "does not match")
    d = copy.deepcopy(doc); d["schema_version"] = 99; bad(d, "newer")
    d = copy.deepcopy(doc); d["mesh"]["cells"][0] = [10 ** 9]; bad(d, "missing vertex")
    d = copy.deepcopy(doc); r = next(iter(d["regions"].values())); r["parent_id"] = "ghost"; bad(d, "missing parent")
    p = tmp_path / "x.json"; p.write_text("{not json")
    with pytest.raises(LoadError):
        load_world(p)
    p.write_bytes(b"\x1f\x8bgarbage")
    with pytest.raises(LoadError):
        load_world(p)


def test_disconnected_biome_region_rejected(world):
    doc = world_to_dict(world)
    from persistence.serializer import decode_field, encode_field
    arr, _ = decode_field(doc["fields"]["biome"])
    reg = max((r for r in world.regions_of("biome")), key=lambda r: r.metadata["cells"])
    other = [r for r in world.regions_of("biome") if r.id != reg.id][0]
    far = np.nonzero(arr == other.metadata["index"])[0]
    arr = arr.copy(); arr[far[0]] = reg.metadata["index"]                   # a stray cell of `reg` inside another region
    doc["fields"]["biome"] = encode_field("biome", arr, None, None)
    bad(doc, "not connected")


# ------------------------------------------------------------------ migrations
def test_migrations_chain_in_order(monkeypatch):
    log = []
    monkeypatch.setitem(migrations.MIGRATIONS, 1, lambda d: (log.append(1), {**d, "a": 1})[1])
    monkeypatch.setitem(migrations.MIGRATIONS, 2, lambda d: (log.append(2), {**d, "b": d["a"] + 1})[1])
    out = migrations.migrate({"schema_version": 1}, current=3)
    assert log == [1, 2] and out["b"] == 2 and out["schema_version"] == 3


def test_migration_errors():
    with pytest.raises(migrations.SchemaError):
        migrations.migrate({"schema_version": 5}, current=3)
    with pytest.raises(migrations.SchemaError):
        migrations.migrate({"schema_version": 2}, current=4)               # no migration registered from 2
    with pytest.raises(migrations.SchemaError):
        migrations.migrate({"schema_version": "x"})
