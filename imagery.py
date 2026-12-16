"""Dated lake delineation and change tracking from georeferenced rasters."""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np


def infer_water_index(bands, valid, threshold):
    green, comparison = bands.astype(np.float32)
    denominator = green + comparison
    index = np.divide(green - comparison, denominator, out=np.zeros_like(green),
                      where=denominator > 0)
    return (index > threshold) & valid & (denominator > 0)


def tile_starts(length, size, step):
    last = max(0, length - size)
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def infer_unet(bands, valid, checkpoint_path, threshold, display_max):
    from PIL import Image
    import torch
    from torch.nn.functional import interpolate
    from train_segmentation import UNet

    if display_max is None:
        if bands.dtype != np.uint8:
            raise ValueError("U-Net expects B08/B04/B03 byte input or an explicit --display-max")
        rgb = bands
    else:
        rgb = (np.clip(bands.astype(np.float32) / display_max, 0, 1) * 255).astype(np.uint8)
    rgb = np.moveaxis(np.where(valid, rgb, 0), 0, -1)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = UNet().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model_size = checkpoint["size"]
    tile_size = 400  # The Kaggle training images span 400 input pixels before resizing.
    height, width = valid.shape
    scores = np.zeros((height, width), dtype=np.float32)
    weights = np.zeros_like(scores)
    taper = np.maximum(np.hanning(tile_size), 0.125)
    tile_weights = np.outer(taper, taper).astype(np.float32)
    with torch.inference_mode():
        for row in tile_starts(height, tile_size, 300):
            for col in tile_starts(width, tile_size, 300):
                window = rgb[row:row + tile_size, col:col + tile_size]
                rows, cols = window.shape[:2]
                if not valid[row:row + rows, col:col + cols].any():
                    continue
                window = np.pad(window, ((0, tile_size - rows), (0, tile_size - cols), (0, 0)), mode="edge")
                patch = Image.fromarray(window).resize((model_size, model_size), Image.Resampling.BILINEAR)
                tensor = torch.from_numpy(np.array(patch)).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255
                logits = model(tensor)
                result = interpolate(logits, size=(tile_size, tile_size), mode="bilinear", align_corners=False)
                weight = tile_weights[:rows, :cols]
                scores[row:row + rows, col:col + cols] += result.sigmoid()[0, 0, :rows, :cols].cpu().numpy() * weight
                weights[row:row + rows, col:col + cols] += weight
    return (scores > threshold * weights) & valid


def polygonize(mask, transform, crs, min_area_m2):
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    from shapely.geometry import mapping, shape
    from shapely.geometry.polygon import orient

    polygons = []
    for geometry, _ in shapes(mask.astype(np.uint8), mask=mask, transform=transform):
        # EPSG:6933 is equal-area and covers the Himalayas.
        area_m2 = shape(transform_geom(crs, "EPSG:6933", geometry)).area
        if area_m2 >= min_area_m2:
            projected = shape(transform_geom(crs, "EPSG:4326", geometry))
            geometry_wgs84 = mapping(orient(projected, sign=1.0))
            polygons.append((geometry_wgs84, area_m2))
    return sorted(polygons, key=lambda item: item[1], reverse=True)


def write_geojson(path, features):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=2) + "\n", encoding="utf-8")


def segment(args):
    import rasterio

    bands = args.bands or ((1, 2, 3) if args.method == "unet" else (1, 2))
    threshold = args.threshold if args.threshold is not None else (0.5 if args.method == "unet" else 0.2)
    if args.method == "unet" and (len(bands) != 3 or not 0 < threshold < 1):
        raise ValueError("U-Net requires three B08/B04/B03 bands and a threshold between 0 and 1")
    if args.method != "unet" and (len(bands) != 2 or not -1 < threshold < 1):
        raise ValueError("NDWI or MNDWI requires two bands and a threshold between -1 and 1")
    with rasterio.open(args.input) as source:
        if source.crs is None:
            raise ValueError("Input raster has no CRS")
        pixels = source.read(bands, masked=True)
        valid = ~np.ma.getmaskarray(pixels).any(axis=0) & np.isfinite(pixels.data).all(axis=0)
        if args.clear_mask:
            with rasterio.open(args.clear_mask) as clear:
                if (clear.crs, clear.transform, clear.shape) != (source.crs, source.transform, source.shape):
                    raise ValueError("Clear-pixel mask must match the input raster grid and CRS")
                valid &= clear.read(1, masked=True).filled(0) == 1
        if args.method == "unet":
            mask = infer_unet(pixels.data, valid, args.checkpoint, threshold, args.display_max)
        else:
            mask = infer_water_index(pixels.data, valid, threshold)
        polygons = polygonize(mask, source.transform, source.crs, args.min_area_m2)
        if args.mask_output:
            args.mask_output.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(args.mask_output, "w", driver="GTiff", width=source.width, height=source.height,
                               count=1, dtype="uint8", nodata=255, transform=source.transform, crs=source.crs) as sink:
                sink.write(np.where(valid, mask, 255).astype(np.uint8), 1)
    features = []
    for index, (geometry, area_m2) in enumerate(polygons, start=1):
        properties = {"observation_date": args.date.isoformat(), "area_m2": area_m2, "area_ha": area_m2 / 10_000,
                      "observation_id": f"{args.basin_id}-{args.date.isoformat()}-{index:04d}",
                      "basin_id": args.basin_id, "segmentation_method": args.method, "source_raster": args.input.name}
        features.append({"type": "Feature", "geometry": geometry, "properties": properties})
    write_geojson(args.output, features)
    print(f"{args.date}: {len(features)} candidate water polygons ({args.method})")


def track_features(features, min_iou):
    from collections import defaultdict
    from shapely.geometry import shape

    grouped = defaultdict(list)
    for feature in features:
        properties = feature["properties"]
        basin = properties.get("basin_id") or "basin"
        observed = date.fromisoformat(properties["observation_date"])
        grouped[basin, observed].append((shape(feature["geometry"]), feature))

    latest = defaultdict(dict)
    counts = defaultdict(int)
    tracked = []
    for (basin, observed), current in sorted(grouped.items()):
        prior = latest[basin]
        matches = []
        for index, (polygon, _) in enumerate(current):
            for lake_id, (previous_polygon, _) in prior.items():
                if not polygon.intersects(previous_polygon):
                    continue
                intersection = polygon.intersection(previous_polygon).area
                union = polygon.area + previous_polygon.area - intersection
                if union > 0 and intersection / union >= min_iou:
                    matches.append((intersection / union, index, lake_id))

        assigned = {}
        used_lakes = set()
        for _, index, lake_id in sorted(matches, reverse=True):
            if index not in assigned and lake_id not in used_lakes:
                assigned[index] = lake_id
                used_lakes.add(lake_id)

        for index, (polygon, feature) in enumerate(current):
            properties = dict(feature["properties"])
            lake_id = assigned.get(index)
            previous = None
            if lake_id is None:
                counts[basin] += 1
                lake_id = f"{basin}-{counts[basin]:04d}"
            else:
                previous = prior[lake_id][1]
            change = properties["area_m2"] - previous["area_m2"] if previous else None
            properties.update(lake_id=lake_id, area_change_m2=change,
                              area_change_pct=(100 * change / previous["area_m2"] if previous else None),
                              previous_observation_date=previous["observation_date"] if previous else None)
            prior[lake_id] = polygon, properties
            tracked.append({**feature, "properties": properties})
    return tracked


def track(args):
    features = []
    for path in args.input:
        collection = json.loads(path.read_text(encoding="utf-8"))
        if collection.get("type") != "FeatureCollection":
            raise ValueError(f"Expected a GeoJSON FeatureCollection in {path}")
        features.extend(collection["features"])
    tracked = track_features(features, args.min_iou)
    write_geojson(args.output, tracked)
    print(f"Tracked {len(tracked)} observations across {len({f['properties']['lake_id'] for f in tracked})} candidates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True)
    command = subcommands.add_parser("segment", help="Delineate water in a dated, cropped GeoTIFF")
    command.add_argument("input", type=Path)
    command.add_argument("--date", type=date.fromisoformat, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--method", choices=("unet", "ndwi", "mndwi"), default="unet")
    command.add_argument("--bands", type=int, nargs="+", help="1-based indices: B08 B04 B03 for U-Net, green NIR for NDWI, or green SWIR for MNDWI")
    command.add_argument("--threshold", type=float)
    command.add_argument("--display-max", type=float, help="Reflectance or DN corresponding to display white; omit for preprocessed byte composites")
    command.add_argument("--checkpoint", type=Path, default=Path("runs/baseline/best_unet.pt"))
    command.add_argument("--basin-id", default="basin")
    command.add_argument("--clear-mask", type=Path, help="Aligned raster with 1 for valid, clear pixels")
    command.add_argument("--mask-output", type=Path)
    command.add_argument("--min-area-m2", type=float, default=1_000)
    command.set_defaults(run=segment)
    command = subcommands.add_parser("track", help="Match polygons through time by spatial intersection")
    command.add_argument("input", type=Path, nargs="+")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--min-iou", type=float, default=0.15)
    command.set_defaults(run=track)
    args = parser.parse_args()
    if hasattr(args, "min_iou") and not 0 < args.min_iou <= 1:
        parser.error("--min-iou must be greater than 0 and at most 1")
    if hasattr(args, "min_area_m2") and args.min_area_m2 <= 0:
        parser.error("--min-area-m2 must be positive")
    if getattr(args, "display_max", None) is not None and args.display_max <= 0:
        parser.error("--display-max must be positive")
    try:
        args.run(args)
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
