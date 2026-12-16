# Glacial Lake Monitoring and GLOF Susceptibility

Open `docs/index.html` for the standalone dashboard. It shows the real Sentinel-2 comparison, published South Lhonak radar observations, documented bridge damage locations and the Kaggle segmentation results. It works offline. External source links require a connection.

```powershell
python dashboard.py
```

Open `http://127.0.0.1:8000` for the local app. `python dashboard.py --bundle runs/my-case` serves a generated case, and `python dashboard.py --bundle runs/my-case --export runs/my-case.html` exports it as a standalone dashboard.

## Build a case from imagery

Install the project's Python dependencies for geospatial processing and supervised evaluation.

```powershell
python -m pip install -r requirements.txt
python train_segmentation.py --archive archive.zip --output runs/baseline
```

The U-Net baseline reads the first 82 image–mask pairs in the Kaggle archive, saved locally as `archive.zip`. Later blocks contain augmented images, including 246 verified rotations or flips. Training uses seeded splits and online rotations. Model selection uses only the validation split. The published test score is from 12 Kaggle patches at 128 × 128 resolution. Run `python fetch_south_lhonak.py` to fetch the two cropped optical scenes and their quality masks.

For a real case, export one GeoTIFF per date for the same lake area. The U-Net expects 8-bit false-color bands in Sentinel-2 B08, B04, B03 order. Provide `--display-max` if feeding scaled reflectance data instead, and validate the resulting stretch against the training images. NDWI expects green and near-infrared bands in that order. `--bands` supports other band orders. Supply an aligned clear-pixel mask for each scene when available. Use scenes from comparable seasons when measuring longer-term growth.

```powershell
python build_case.py --scene 2022-09-20=data/before.tif --scene 2023-09-20=data/after.tif --clear-mask 2023-09-20=data/after_clear.tif --basin teesta --label 'Teesta lake observations' --source 'Copernicus Sentinel-2 L2A' --output runs/my-case
```

The segmenter emits water polygons, and the tracker assigns lake IDs by spatial overlap. Review the polygons against an inventory or lake-specific region of interest before treating them as glacial lakes. Track results include area, change from the previous observation and the source date. Dates without a detected polygon do not imply zero area.

## Susceptibility and downstream layers

Use `--feature-dem PATH` to derive median elevation and slope in a 150 m strip around each dated lake outline. `--glaciers PATH` accepts nearby glacier outlines as WGS84 GeoJSON and derives the nearest outline distance. Use DEM and glacier inputs representative of the observation period. The build also accepts optional `--terrain` and `--climate` CSV inputs. Terrain uses `lake_id`, `elevation_m`, `shore_slope_deg`, and `glacier_distance_m`. Climate uses `lake_id`, `observation_date`, `precip_30d_mm`, and `mean_temp_30d_c`. The screening score uses available indicators and requires at least two. See `python susceptibility.py --help` for the supervised label schema. Historical event matches need usable pre-event features, comparable observation windows and confirmed monitoring coverage for controls.

With `--dem PATH --outlet LON LAT`, the build can run terrain-based downstream screening for the chosen lake. Pass `--exposure-lake ID` for a case with multiple lakes. Add `--asset PATH` for each WGS84 GeoJSON layer of roads, settlements or other assets. The result traces terrain-derived flow and reports intersections with a fixed-width corridor. `--inundation PATH --inundation-source NAME` displays a separately produced hydraulic scenario. The project does not generate a hydraulic simulation from the terrain corridor.

The dashboard review flag uses a 20% change threshold between the first and last displayed observations. It is an exploratory threshold for manual review and has no operational warning function.

## South Lhonak case and sources

- The published 28 September and 4 October 2023 SAR estimates are 167.4 ha and 60.3 ha. The immediate difference is 107.1 ha. The dot marks the approximate lake location, not the boundary. [NRSC/ISRO comparison map](https://ndem.nrsc.gov.in/documents/Disaster_Document/2023/SK/skflood50dsc04102023/skflood50dsc04102023_vap3.pdf) · [Lake coordinates](https://en.wikipedia.org/wiki/South_Lhonak_Lake)
- The 31 bridge points are reported locations of observed damage from Table S6. The source does not define an inundation polygon. [Sattar et al., Science](https://doi.org/10.1126/science.ads2659) · [Supplement](https://eprints.whiterose.ac.uk/224098/)
- The local baseline uses [Aatish Shrestha’s Kaggle segmentation archive](https://www.kaggle.com/datasets/aatishshresthaa/glacial-lake-dataset). Lake-event training would require a separate join with a lake inventory and GLOF catalog. [Hi-MAG](https://essd.copernicus.org/articles/13/741/2021/) · [ICIMOD event catalog](https://rds.icimod.org/metadata/8881454b-6f7c-461b-95c2-eaf7618230d9)
- Published South Lhonak DEMs and a reconstruction package are available through the study repository. Its r.avaflow files are restricted. [DEMs](https://zenodo.org/records/13122207) · [Reconstruction package](https://zenodo.org/records/13254778)
