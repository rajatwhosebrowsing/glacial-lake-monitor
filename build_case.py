"""Build a dashboard bundle from dated GeoTIFFs and optional GIS inputs."""

import argparse
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def run(module, *args):
    subprocess.run([sys.executable, str(ROOT / module), *map(str, args)], check=True)


def dated_path(value):
    try:
        day, filename = value.split("=", 1)
        return date.fromisoformat(day), Path(filename).resolve(strict=True)
    except (ValueError, OSError) as error:
        raise argparse.ArgumentTypeError(f"Expected YYYY-MM-DD=existing-file, received {value}") from error


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def build(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Output already exists. Choose a fresh bundle path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="glacial-case-", dir=output.parent) as work:
        workspace = Path(work)
        bundle = workspace / "bundle"
        bundle.mkdir()
        observations = []
        masks = dict(args.clear_mask)
        for day, image in sorted(args.scene):
            observation = workspace / f"{day}.geojson"
            options = []
            if day in masks:
                options.extend(["--clear-mask", masks[day]])
            if args.bands:
                options.extend(["--bands", *args.bands])
            if args.display_max is not None:
                options.extend(["--display-max", args.display_max])
            run("imagery.py", "segment", image, "--date", day, "--method", args.method,
                "--basin-id", args.basin, "--checkpoint", args.checkpoint, "--output", observation, *options)
            observations.append(observation)

        lakes = bundle / "lakes.geojson"
        run("imagery.py", "track", *observations, "--output", lakes)
        collection = json.loads(lakes.read_text(encoding="utf-8"))
        if args.feature_dem or args.glaciers:
            from terrain_features import add_terrain_features

            write_json(lakes, add_terrain_features(collection, args.feature_dem, args.glaciers))
        features = collection["features"]
        lake_ids = {feature["properties"]["lake_id"] for feature in features}
        if not lake_ids:
            raise ValueError("Segmentation found no lake candidates in the supplied scenes.")
        inputs = []
        for option in ("terrain", "climate", "labels"):
            if getattr(args, option) is not None:
                inputs.extend([f"--{option}", getattr(args, option)])
        run("susceptibility.py", "--lakes", lakes, "--output", bundle / "susceptibility.json", *inputs)

        if args.dem:
            lake_id = args.exposure_lake
            if lake_id is None and len(lake_ids) == 1:
                lake_id = next(iter(lake_ids))
            if lake_id not in lake_ids:
                raise ValueError(f"Choose --exposure-lake from {', '.join(sorted(lake_ids))}")
            options = [value for asset in args.asset for value in ("--asset", asset)]
            if args.inundation:
                options.extend(["--inundation", args.inundation, "--inundation-source", args.inundation_source])
            exposure = bundle / "exposure.geojson"
            run("downstream.py", "--dem", args.dem, "--outlet", *args.outlet, "--output", exposure, *options)
            result = json.loads(exposure.read_text(encoding="utf-8"))
            for feature in result["features"]:
                feature["properties"]["lake_id"] = lake_id
            write_json(exposure, result)

        write_json(bundle / "provenance.json", {
            "label": args.label,
            "basin": args.basin,
            "source": args.source,
            "segmentation": args.method,
            "feature_dem": args.feature_dem.name if args.feature_dem else None,
            "glaciers": args.glaciers.name if args.glaciers else None,
            "scenes": [{"date": day.isoformat(), "filename": path.name,
                        "clear_mask": masks[day].name if day in masks else None} for day, path in sorted(args.scene)],
        })
        bundle.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", action="append", type=dated_path, required=True)
    parser.add_argument("--clear-mask", action="append", type=dated_path, default=[])
    parser.add_argument("--basin", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--source", required=True, help="Dataset attribution and whether inputs are synthetic")
    parser.add_argument("--method", choices=("unet", "ndwi", "mndwi"), default="unet")
    parser.add_argument("--bands", nargs="+", type=int)
    parser.add_argument("--display-max", type=float)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "baseline" / "best_unet.pt")
    for option in ("terrain", "climate", "labels", "dem", "inundation", "feature-dem", "glaciers"):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--outlet", type=float, nargs=2, metavar=("LON", "LAT"))
    parser.add_argument("--asset", action="append", type=Path, default=[])
    parser.add_argument("--exposure-lake")
    parser.add_argument("--inundation-source")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    days = {day for day, _ in args.scene}
    mask_days = {day for day, _ in args.clear_mask}
    if len(days) != len(args.scene) or len(mask_days) != len(args.clear_mask) or mask_days - days:
        parser.error("Provide a single scene per date and at most one clear mask for each scene date.")
    if args.dem and not args.outlet:
        parser.error("--dem requires --outlet LON LAT")
    if not args.dem and (args.outlet or args.asset or args.inundation or args.exposure_lake):
        parser.error("Exposure options require --dem")
    if bool(args.inundation) != bool(args.inundation_source):
        parser.error("Provide both --inundation and --inundation-source for a hydraulic layer")
    try:
        build(args)
    except (ValueError, ImportError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Dashboard bundle saved to {args.output}")


if __name__ == "__main__":
    main()
