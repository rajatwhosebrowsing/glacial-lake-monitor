"""Extract terrain statistics beside dated lake outlines."""

from pathlib import Path
import json

import numpy as np


def terrain_statistics(elevation, shoreline, x_spacing, y_spacing):
    dy, dx = np.gradient(elevation, y_spacing, x_spacing)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    result = {}
    for name, values in (("elevation_m", elevation), ("shore_slope_deg", slope)):
        samples = values[shoreline & np.isfinite(values)]
        if samples.size:
            result[name] = round(float(np.median(samples)), 2)
    return result


def add_terrain_features(collection, dem_path=None, glacier_path=None, shore_width_m=150):
    from pyproj import CRS, Transformer
    from shapely.geometry import mapping, shape
    from shapely.ops import transform

    glaciers = []
    if glacier_path:
        source = json.loads(Path(glacier_path).read_text(encoding="utf-8"))
        if source.get("type") != "FeatureCollection":
            raise ValueError("Glacier input must be a WGS84 GeoJSON FeatureCollection.")
        glaciers = [shape(item["geometry"]) for item in source["features"] if item.get("geometry")]

    if dem_path:
        import rasterio
        from rasterio.features import geometry_mask, geometry_window
        from rasterio.errors import WindowError
        from rasterio.vrt import WarpedVRT

    for feature in collection["features"]:
        outline = shape(feature["geometry"])
        if outline.is_empty or outline.geom_type not in {"Polygon", "MultiPolygon"}:
            continue
        center = outline.representative_point()
        if not -80 < center.y < 84 or not -180 <= center.x <= 180:
            raise ValueError("Terrain extraction expects WGS84 outlines within the UTM latitude range.")
        zone = min(60, int((center.x + 180) // 6) + 1)
        metric = CRS.from_epsg((32600 if center.y >= 0 else 32700) + zone)
        forward = Transformer.from_crs("EPSG:4326", metric, always_xy=True)
        lake = transform(forward.transform, outline)
        if glaciers:
            distances = [lake.distance(transform(forward.transform, geometry))
                         for geometry in glaciers if not geometry.is_empty]
            if distances:
                feature["properties"]["glacier_distance_m"] = round(min(distances), 2)
        if dem_path:
            ring = lake.buffer(shore_width_m).difference(lake)
            with rasterio.open(dem_path) as original:
                if not original.crs:
                    raise ValueError("The feature DEM must have a coordinate reference system.")
                with WarpedVRT(original, crs=metric, dtype="float32", nodata=np.nan) as dem:
                    try:
                        window = geometry_window(dem, [mapping(ring)], pad_x=1, pad_y=1)
                    except WindowError:
                        continue
                    elevations = dem.read(1, window=window, masked=True).filled(np.nan)
                    if min(elevations.shape) < 2:
                        continue
                    grid = dem.window_transform(window)
                    shoreline = geometry_mask([mapping(ring)], elevations.shape, grid, invert=True)
                    feature["properties"].update(terrain_statistics(elevations, shoreline, abs(grid.a), abs(grid.e)))
    return collection
