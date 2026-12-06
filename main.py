"""Command line entry point: serve the interface, generate a world, or inspect a save."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.config import ConfigError, load_settings  # noqa: E402


def cmd_serve(a):
    import uvicorn
    from interface.api import create_app
    app = create_app(load_settings(a.data), a.saves)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


def cmd_generate(a):
    from core.pipeline import generate_world
    from persistence.serializer import save_world
    settings = load_settings(a.data)
    scenario = json.loads(a.scenario) if a.scenario.strip().startswith("{") else a.scenario
    world, report = generate_world(settings, scenario, a.seed, to_stage=a.to_stage)
    if a.finalize or a.names:
        from core.narrative.stage import run_narrative
        from core.pipeline import finalize_world
        finalize_world(world)
        print("finalized: the geography is now permanent")
        if a.names:
            rep = run_narrative(world, "names", tags={"magic": a.magic})
            print(f"names: {rep['named']} origins drawn")
    for stage, t in report["timings"].items():
        print(f"{stage:10s} {t:6.2f}s  {world.stages[stage].status}")
    print(f"total {report['total_seconds']:.2f}s")
    if a.out:
        print("saved", save_world(world, a.out))


def cmd_check(a):
    settings = load_settings(a.data)
    print(f"configuration OK: {settings.K} biomes, scenarios: {', '.join(settings.rules['scenarios'])}")


def cmd_inspect(a):
    from interface.inspector import world_summary
    from persistence.loader import load_world
    w = load_world(a.file)
    print(json.dumps(world_summary(w), indent=2, default=str)[:6000])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=None, help="directory with the YAML configuration (default: ./data)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    s.add_argument("--saves", default=str(ROOT / "saves")); s.set_defaults(fn=cmd_serve)
    g = sub.add_parser("generate"); g.add_argument("--scenario", default="japan_like"); g.add_argument("--seed", type=int, default=1)
    g.add_argument("--to-stage", default=None)
    g.add_argument("--finalize", action="store_true", help="make the geography permanent")
    g.add_argument("--names", action="store_true", help="finalize and generate name origins")
    g.add_argument("--magic", action="store_true", help="allow magic and supernatural origins"); g.add_argument("--out", default=None); g.set_defaults(fn=cmd_generate)
    c = sub.add_parser("check"); c.set_defaults(fn=cmd_check)
    i = sub.add_parser("inspect"); i.add_argument("file"); i.set_defaults(fn=cmd_inspect)
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
