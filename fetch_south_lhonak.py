"""Fetch cropped South Lhonak Sentinel-2 L2A imagery from public Earth Search assets."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds


SCENES = {
    "2023-09-26": "S2B_45RXL_20230926_0_L2A",
    "2023-10-09": "S2B_45RXL_20231009_0_L2A",
}
BANDS = ("B08", "B04", "B03")
BOUNDS = (88.152, 27.897, 88.216, 27.934)
FILL = -9999.0


def tile_root(day, scene):
    month = int(day[5:7])
    return f"https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/45/R/XL/2023/{month}/{scene}"


def covering_window(dataset, bounds):
    window = from_bounds(*bounds, transform=dataset.transform)
    col, row = math.floor(window.col_off), math.floor(window.row_off)
    right, bottom = math.ceil(window.col_off + window.width), math.ceil(window.row_off + window.height)
    return Window(col, row, right - col, bottom - row).intersection(Window(0, 0, dataset.width, dataset.height))


def fetch_scene(root, day, folder):
    with rasterio.open(f"{root}/{BANDS[0]}.tif") as first:
        bounds = transform_bounds("EPSG:4326", first.crs, *BOUNDS)
        window = covering_window(first, bounds)
        grid = first.window_transform(window)
        profile = dict(driver="GTiff", crs=first.crs, transform=grid, width=int(window.width),
                       height=int(window.height), compress="deflate")
        raw = [first.read(1, window=window, masked=True)]
        for band in BANDS[1:]:
            with rasterio.open(f"{root}/{band}.tif") as other:
                if (other.crs, other.transform, other.shape) != (first.crs, first.transform, first.shape):
                    raise ValueError(f"Grid mismatch for {day} {band}")
                raw.append(other.read(1, window=window, masked=True))

    valid = ~np.any([np.ma.getmaskarray(band) for band in raw], axis=0)
    if not valid.any():
        raise ValueError(f"The projected lake crop has no satellite pixels on {day}.")
    with rasterio.open(folder / f"{day}.tif", "w", count=3, dtype="float32", nodata=FILL, **profile) as dst:
        for index, (name, band) in enumerate(zip(BANDS, raw), start=1):
            reflectance = band.data.astype(np.float32) * 0.0001 - 0.1
            dst.write(np.where(valid, reflectance, FILL), index)
            dst.set_band_description(index, name)

    with rasterio.open(f"{root}/SCL.tif") as scl:
        quality_bounds = transform_bounds("EPSG:4326", scl.crs, *BOUNDS)
        quality_window = covering_window(scl, quality_bounds)
        quality = np.zeros(valid.shape, dtype=np.uint8)
        reproject(scl.read(1, window=quality_window), quality,
                  src_transform=scl.window_transform(quality_window), src_crs=scl.crs, src_nodata=0,
                  dst_transform=grid, dst_crs=profile["crs"], dst_nodata=0, resampling=Resampling.nearest)
    clear = valid & np.isin(quality, (4, 5, 6))
    with rasterio.open(folder / f"{day}_clear.tif", "w", count=1, dtype="uint8", nodata=0, **profile) as dst:
        dst.write(clear.astype(np.uint8), 1)
    print(f"{day}: {valid.mean():.1%} valid coverage and {clear.mean():.1%} clear pixels across the crop", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data" / "south_lhonak")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    names = [f"{day}{suffix}.tif" for day in SCENES for suffix in ("", "_clear")] + ["sentinel_sources.json"]
    if any((args.output / name).exists() for name in names):
        parser.error("The output already contains scene files. Choose a fresh --output directory.")
    try:
        with TemporaryDirectory(prefix="sentinel-crop-", dir=args.output) as staging:
            staged = Path(staging)
            sources = {}
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="25"):
                for day, scene in SCENES.items():
                    root = tile_root(day, scene)
                    fetch_scene(root, day, staged)
                    sources[day] = {"scene": scene, "assets": {band: f"{root}/{band}.tif" for band in (*BANDS, "SCL")}}
            manifest = {"provider": "Copernicus Sentinel-2 L2A via Element 84 Earth Search",
                        "bounds_wgs84": BOUNDS, "output_bands": BANDS, "scenes": sources}
            (staged / "sentinel_sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for name in names:
                (staged / name).rename(args.output / name)
    except (OSError, ValueError, rasterio.errors.RasterioError) as error:
        parser.exit(1, f"Satellite download failed: {error}\n")
    print(f"Cropped satellite files saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
