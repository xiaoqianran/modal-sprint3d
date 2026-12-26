#!/usr/bin/env python3
"""Generate a scene GLB from an image and manually labeled instance masks.

The manifest has the form
  {"image":"t016.jpg","parts":[{"id":"tram","mask":"tram.png"}]}
Paths are relative to the manifest directory. Masks are white on black and
must use the image's original pixel dimensions.

Example: python scripts/infer_scene.py --manifest scene.json --output scene.glb --offline
Run in the same inference environment as scripts/infer.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="destination GLB (required unless --validate-only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-quality", choices=("student", "shape_teacher"), default="shape_teacher")
    parser.add_argument("--students")
    parser.add_argument("--pixal3d")
    parser.add_argument("--pixal3d-src")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="validate masks and print their crop sizes")
    args = parser.parse_args(argv)
    if not args.validate_only and args.output is None:
        parser.error("--output is required for generation")
    if args.output is not None and args.output.suffix.lower() != ".glb":
        parser.error("--output must be a .glb file")

    from sprint3d.scene import assemble_scene, load_scene_input, masked_crop

    image, masks = load_scene_input(args.manifest, json.loads(args.manifest.read_text(encoding="utf-8-sig")))
    if args.validate_only:
        print(json.dumps({name: masked_crop(image, mask)[1] for name, mask in masks.items()}, indent=2))
        return 0

    from sprint3d.config import Config, GeometrySettings, quality_levers
    from sprint3d.pipeline import Sprint3D, configure_process
    from sprint3d.weights import WeightPaths

    configure_process()
    weights = WeightPaths.from_env(pixal3d_src=args.pixal3d_src, pixal3d=args.pixal3d, students=args.students,
                                   offline=True if args.offline else None)
    config = Config(background_mode="preserve", geometry=GeometrySettings(mode="landscape"),
                    levers=quality_levers(args.model_quality))
    model = Sprint3D.load(config, weights)
    report = assemble_scene(model, image, masks, args.output, args.seed)
    print(json.dumps({"output": str(args.output), "parts": report}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
