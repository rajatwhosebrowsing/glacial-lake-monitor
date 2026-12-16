"""Screen downstream exposure along a terrain-derived flow path."""

import argparse
import heapq
import json
import math
from pathlib import Path

import numpy as np


NEIGHBORS = tuple(
    (row, col) for row in (-1, 0, 1) for col in (-1, 0, 1) if row or col
)
BRIDGE_SOURCE = "https://doi.org/10.1126/science.ads2659"
BRIDGE_TABLE = "https://eprints.whiterose.ac.uk/224098/"
BRIDGE_COORDINATES = (
    (88.3029, 27.8781), (88.3762, 27.8807), (88.5293, 27.7612), (88.5386, 27.7567),
    (88.5544, 27.7320), (88.5590, 27.7246), (88.5969, 27.6664), (88.6040, 27.6591),
    (88.6038, 27.6563), (88.6092, 27.6422), (88.6192, 27.6267), (88.6224, 27.6181),
    (88.6289, 27.6137), (88.6465, 27.6017), (88.6566, 27.5910), (88.6542, 27.5662),
    (88.6448, 27.5501), (88.6436, 27.5498), (88.5809, 27.5286), (88.5418, 27.5276),
    (88.5265, 27.5092), (88.5239, 27.4788), (88.5156, 27.4116), (88.5157, 27.4110),
    (88.4802, 27.3724), (88.4585, 27.2496), (88.4767, 27.2421), (88.4914, 27.2314),
    (88.4853, 27.2045), (88.4973, 27.1855), (88.5017, 27.1316),
)


def trace_flow(elevations, outlet):
    """Fill local depressions and trace an eight-direction drainage path."""
    valid = np.isfinite(elevations)
    height, width = valid.shape
    row, col = outlet
    if not (0 <= row < height and 0 <= col < width and valid[row, col]):
        raise ValueError("Outlet is outside the valid elevation grid")

    # Seed edges of the available DEM, including gaps where elevation is unknown.
    padded = np.pad(valid, 1)
    interior = valid.copy()
    for dr, dc in NEIGHBORS:
        interior &= padded[1 + dr:1 + dr + height, 1 + dc:1 + dc + width]
    edge = valid & ~interior
    visited = ~valid | edge
    filled = elevations.copy()
    parent = np.full(valid.shape, -1, dtype=np.int64)
    queue = [(float(filled[r, c]), int(r), int(c)) for r, c in np.argwhere(edge)]
    heapq.heapify(queue)
    while queue:
        level, r, c = heapq.heappop(queue)
        for dr, dc in NEIGHBORS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < height and 0 <= cc < width and not visited[rr, cc]:
                visited[rr, cc] = True
                filled[rr, cc] = max(level, filled[rr, cc])
                parent[rr, cc] = r * width + c
                heapq.heappush(queue, (filled[rr, cc], rr, cc))

    path = [(row, col)]
    while not edge[row, col]:
        downstream = []
        for dr, dc in NEIGHBORS:
            rr, cc = row + dr, col + dc
            drop = filled[row, col] - filled[rr, cc]
            if drop > 0:
                downstream.append((drop / math.hypot(dr, dc), rr, cc))
        if downstream:
            _, row, col = max(downstream)
        else:
            row, col = divmod(int(parent[row, col]), width)
        path.append((row, col))
    return path


def load_dem(path, outlet, extent_km, resolution_m):
    import rasterio
    from pyproj import CRS, Transformer
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    lon, lat = outlet
    zone = min(60, int((lon + 180) // 6) + 1)
    crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
    project = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    unproject = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
    x, y = project(lon, lat)
    radius = extent_km * 1000
    # Center the outlet within its cell; the warp clips to the requested window.
    half_width = math.ceil(radius / resolution_m)
    size = 2 * half_width + 1
    if size * size > 2_000_000:
        raise ValueError("Elevation window exceeds two million cells; reduce --extent-km or coarsen --resolution-m")
    outer_radius = (half_width + 0.5) * resolution_m
    transform = from_origin(x - outer_radius, y + outer_radius, resolution_m, resolution_m)
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError("Elevation raster needs a coordinate reference system")
        with WarpedVRT(source, crs=crs, transform=transform, width=size, height=size,
                       dtype="float64", nodata=np.nan, resampling=Resampling.bilinear) as dem:
            grid = dem.read(1, masked=True).filled(np.nan)
    return grid, (half_width, half_width), transform, project, unproject


def feature(kind, geometry_type, coordinates, **properties):
    return {
        "type": "Feature",
        "geometry": {"type": geometry_type, "coordinates": coordinates},
        "properties": {"kind": kind, **properties},
    }


def historical_bridge_observations():
    """Return the bridge observations documented in Sattar et al., Table S6."""
    return {
        "type": "FeatureCollection",
        "features": [
            feature("observed_bridge_damage", "Point", point, name=f"Bridge B{i}",
                    lake_id="south-lhonak", impact="Observed damage", source=BRIDGE_SOURCE,
                    source_table="S6")
            for i, point in enumerate(BRIDGE_COORDINATES, start=1)
        ],
        "summary": {
            "classification": "Observed downstream impacts from the October 2023 South Lhonak GLOF",
            "lake_id": "south-lhonak", "source": BRIDGE_SOURCE, "supplement": BRIDGE_TABLE,
            "source_table": "S6", "observed_major_bridges": len(BRIDGE_COORDINATES),
            "synthetic": False,
        },
    }


def read_features(path):
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload.get("type") == "Feature":
        return [payload]
    if payload.get("type") != "FeatureCollection":
        raise ValueError(f"Expected a GeoJSON Feature or FeatureCollection in {path}")
    return payload["features"]


def spatial_overlay(xy, project, unproject, assets, inundation, inundation_source, corridor_m):
    from shapely.geometry import LineString, mapping, shape
    from shapely.ops import transform, unary_union

    corridor = LineString(xy).buffer(corridor_m)
    corridor_geo = mapping(transform(unproject, corridor))
    features = [feature("screening_corridor", corridor_geo["type"], corridor_geo["coordinates"],
                        half_width_m=corridor_m)]
    hydraulic = None
    if inundation is not None:
        polygons = [shape(item["geometry"]) for item in read_features(inundation)]
        if not polygons or any(poly.geom_type not in {"Polygon", "MultiPolygon"} or
                               not poly.is_valid or poly.is_empty for poly in polygons):
            raise ValueError("The supplied hydraulic scenario must contain valid inundation polygons")
        hydraulic = transform(project, unary_union(polygons))
        geometry = mapping(transform(unproject, hydraulic))
        features.append(feature("hydraulic_inundation", geometry["type"], geometry["coordinates"],
                                source=inundation_source))
    feature_counts = []
    for path in assets:
        screened, flooded = 0, 0
        for item in read_features(path):
            if item.get("geometry") is None:
                continue
            geometry = transform(project, shape(item["geometry"]))
            in_corridor = corridor.intersects(geometry)
            in_flood_area = hydraulic is not None and hydraulic.intersects(geometry)
            screened += in_corridor
            flooded += in_flood_area
            if in_corridor or in_flood_area:
                properties = dict(item.get("properties") or {})
                features.append({"type": "Feature", "geometry": item["geometry"], "properties": {
                    **properties, "kind": "asset", "source": path.name,
                    "in_corridor": in_corridor, "in_hydraulic_inundation": in_flood_area,
                }})
        feature_counts.append({"source": path.name, "corridor_intersections": screened,
                               "hydraulic_intersections": flooded if hydraulic is not None else None})
    return features, feature_counts


def screen(dem, outlet, assets=(), corridor_m=100, extent_km=15,
           inundation=None, inundation_source=None, dem_source=None, resolution_m=30):
    """Return GeoJSON for one explicitly supplied, WGS84 lake outlet."""
    if inundation is not None and not inundation_source:
        raise ValueError("Provide the source and scenario name for the inundation polygon")
    if not all(map(math.isfinite, (*outlet, corridor_m, extent_km, resolution_m))):
        raise ValueError("Coordinates and distances must be finite")
    if not (-180 <= outlet[0] <= 180 and -80 <= outlet[1] <= 84):
        raise ValueError("Provide longitude and latitude within the UTM coverage area")
    if corridor_m <= 0 or extent_km <= 0 or resolution_m <= 0:
        raise ValueError("Screening distances must be positive")
    grid, start, transform, project, unproject = load_dem(Path(dem), outlet, extent_km, resolution_m)
    cells = trace_flow(grid, start)
    if len(cells) < 2:
        raise ValueError("The outlet lies on an elevation-data edge; use a larger or more complete raster")
    xy = [transform * (col + 0.5, row + 0.5) for row, col in cells]
    coords = [unproject(*point) for point in xy]
    features, counts = spatial_overlay(
        xy, project, unproject, [Path(path) for path in assets],
        Path(inundation) if inundation is not None else None, inundation_source, corridor_m,
    )
    features.insert(0, feature("flow_path", "LineString", coords))
    features.append(feature("outlet", "Point", outlet))
    return {
        "type": "FeatureCollection", "features": features,
        "summary": {
            "classification": "Terrain-based exposure screening",
            "method": "Depression-filled D8 path; fixed-width distance buffer",
            "source_dem": dem_source or Path(dem).name,
            "dem_grid_resolution_m": resolution_m,
            "source_inundation": inundation_source if inundation is not None else None,
            "corridor_half_width_m": corridor_m,
            "path_length_m": round(sum(math.dist(a, b) for a, b in zip(xy, xy[1:])), 1),
            "end_condition": "edge of DEM analysis window or missing elevation",
            "asset_counts": counts,
        },
    }


def demo_screen(outlet=(88.20, 27.92), corridor_m=100):
    """Run the screening path on a marked synthetic terrain and asset fixture."""
    if not math.isfinite(corridor_m) or corridor_m <= 0:
        raise ValueError("Screening distance must be finite and positive")
    rows, columns = np.indices((100, 80))
    terrain = (1500 - 3 * rows + 2 * abs(columns - 40)).astype(float)
    terrain[25, 40] = 100
    cells = trace_flow(terrain, (10, 40))
    cell_m = 30
    lon, lat = outlet

    def to_lonlat(east, north):
        return (lon + east / (111_320 * math.cos(math.radians(lat))), lat + north / 111_320)

    xy = [((col - 40) * cell_m, (10 - row) * cell_m) for row, col in cells]
    path = np.asarray(xy, dtype=float)
    lengths = np.diff(path, axis=0)
    length_squared = np.einsum("ij,ij->i", lengths, lengths)
    end_y = xy[-1][1]
    corridor = [[-corridor_m, 0], [corridor_m, 0], [corridor_m, end_y],
                [-corridor_m, end_y], [-corridor_m, 0]]
    features = [
        feature("flow_path", "LineString", [to_lonlat(*point) for point in xy], synthetic=True),
        feature("outlet", "Point", outlet, synthetic=True),
        feature("screening_corridor", "Polygon", [[to_lonlat(*point) for point in corridor]],
                half_width_m=corridor_m, synthetic=True),
    ]
    count = 0
    for name, east, north in [("Example bridge", 30, -700), ("Example settlement", 260, -850)]:
        offsets = np.array([east, north]) - path[:-1]
        fractions = np.clip(np.einsum("ij,ij->i", offsets, lengths) / length_squared, 0, 1)
        distance = np.linalg.norm(offsets - fractions[:, None] * lengths, axis=1).min()
        inside = bool(distance <= corridor_m)
        count += inside
        if inside:
            features.append(feature("asset", "Point", to_lonlat(east, north), name=name,
                                    in_corridor=inside, synthetic=True))
    return {
        "type": "FeatureCollection", "features": features,
        "summary": {
            "classification": "Synthetic terrain-based exposure screening",
            "method": "Depression-filled D8 path; fixed-width distance buffer",
            "source_dem": "Synthetic fixture",
            "source_inundation": None,
            "synthetic": True,
            "corridor_half_width_m": corridor_m,
            "path_length_m": round(sum(math.dist(a, b) for a, b in zip(xy, xy[1:])), 1),
            "end_condition": "edge of synthetic elevation grid",
            "asset_counts": [{"source": "Synthetic fixture", "corridor_intersections": count,
                              "hydraulic_intersections": None}],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dem", type=Path, help="Georeferenced elevation TIFF")
    source.add_argument("--demo", action="store_true", help="Use marked synthetic terrain and assets")
    source.add_argument("--historical-bridges", action="store_true",
                        help="Export the published locations of 31 damaged major bridges")
    parser.add_argument("--outlet", type=float, nargs=2, metavar=("LON", "LAT"))
    parser.add_argument("--asset", action="append", default=[], type=Path,
                        help="WGS84 GeoJSON asset layer; repeat for additional layers")
    parser.add_argument("--corridor-m", type=float, default=100, help="Distance on each side of the path")
    parser.add_argument("--extent-km", type=float, default=15, help="DEM processing extent around the outlet")
    parser.add_argument("--resolution-m", type=float, default=30, help="DEM analysis grid size in metres")
    parser.add_argument("--inundation", type=Path, help="Optional WGS84 external hydraulic scenario polygons")
    parser.add_argument("--inundation-source", help="Source and scenario name for those polygons")
    parser.add_argument("--dem-source", help="DEM attribution or provenance string")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.dem is not None and args.outlet is None:
        parser.error("--dem requires --outlet LON LAT")
    if args.dem is None and (args.asset or args.inundation or args.inundation_source or args.dem_source):
        parser.error("Asset layers, elevation provenance and inundation require --dem")
    try:
        if args.historical_bridges:
            data = historical_bridge_observations()
        elif args.demo:
            data = demo_screen(args.outlet or (88.20, 27.92), args.corridor_m)
        else:
            data = screen(args.dem, args.outlet, args.asset, args.corridor_m, args.extent_km,
                          args.inundation, args.inundation_source, args.dem_source, args.resolution_m)
    except (ImportError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
