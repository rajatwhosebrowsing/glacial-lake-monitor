"""Assemble lake features, rank screening indicators, and evaluate matched event labels."""

import argparse
import csv
from datetime import date
import json
import math
from pathlib import Path


# These bounds are transparent prototype heuristics with no calibration to GLOF frequency.
RULES = {
    "area_ha": (5, 100),
    "growth_pct_per_year": (0, 20),
    "shore_slope_deg": (15, 45),
    "glacier_distance_m": (2000, 0),
}
MODEL_FIELDS = tuple(RULES) + ("elevation_m", "precip_30d_mm", "mean_temp_30d_c")


def _number(row, field, low=-math.inf, high=math.inf):
    value = row.get(field)
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"Invalid {field} for lake {row.get('lake_id')}: {value}")
    return number


def _lake_id(row):
    value = str(row.get("lake_id") or "").strip()
    if not value:
        raise ValueError("Every record requires lake_id")
    return value


def read_rows(path):
    if path.suffix.lower() in (".json", ".geojson"):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict) and payload.get("type") == "FeatureCollection":
            return [feature["properties"] for feature in payload["features"]]
        if isinstance(payload, list):
            return payload
        raise ValueError(f"Expected a list or a GeoJSON FeatureCollection in {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _index(rows, field=None):
    by_key = {}
    for row in rows:
        key = (_lake_id(row), date.fromisoformat(row[field])) if field else _lake_id(row)
        if key in by_key:
            raise ValueError(f"Duplicate record for {key}")
        by_key[key] = row
    return by_key


def load_lake_features(lakes, terrain=(), climate=()):
    """Produce dated features, using only observations available as of that date."""
    observations = _index(lakes, "observation_date")
    terrain_by_id = _index(terrain)
    climate_by_date = _index(climate, "observation_date")
    result, initial = [], {}
    if not observations:
        raise ValueError("At least one lake observation is required")
    for (lake_id, observed), row in sorted(observations.items()):
        topography = terrain_by_id.get(lake_id, {})
        weather = climate_by_date.get((lake_id, observed), {})
        if topography.get("observation_date") and date.fromisoformat(topography["observation_date"]) > observed:
            topography = {}
        terrain_fields = ("elevation_m", "shore_slope_deg", "glacier_distance_m")
        climate_fields = ("precip_30d_mm", "mean_temp_30d_c")
        row = {**row, **{key: topography[key] for key in terrain_fields if key in topography},
               **{key: weather[key] for key in climate_fields if key in weather}}
        area = _number(row, "area_ha", 0)
        if area is None or area == 0:
            raise ValueError(f"Positive area_ha required for {lake_id} on {observed}")
        initial_date, initial_area = initial.setdefault(lake_id, (observed, area))
        elapsed_days = (observed - initial_date).days
        growth = (area / initial_area - 1) * 100 * 365.25 / elapsed_days if elapsed_days >= 180 else None
        result.append({
            "lake_id": lake_id, "basin_id": row.get("basin_id") or None, "observation_date": observed.isoformat(),
            "area_ha": area, "growth_pct_per_year": growth,
            "elevation_m": _number(row, "elevation_m", -500, 9000),
            "shore_slope_deg": _number(row, "shore_slope_deg", 0, 90),
            "glacier_distance_m": _number(row, "glacier_distance_m", 0),
            "precip_30d_mm": _number(row, "precip_30d_mm", 0),
            "mean_temp_30d_c": _number(row, "mean_temp_30d_c", -100, 70),
        })
    return result


def _latest(rows):
    return {row["lake_id"]: row for row in sorted(rows, key=lambda row: row["observation_date"])}


def screen_lakes(rows):
    screening = []
    for row in _latest(rows).values():
        components = {}
        for field, (lower, upper) in RULES.items():
            value = row[field]
            if value is not None:
                components[field] = round(100 * min(max((value - lower) / (upper - lower), 0), 1), 2)
        available = len(components)
        score = round(sum(components.values()) / available, 2) if available >= 2 else None
        band = ("insufficient data" if score is None else
                "lower" if score < 34 else "moderate" if score < 67 else "higher")
        screening.append({**row, "screening_score": score, "screening_band": band,
                          "components": components, "completeness": available / len(RULES)})
    return sorted(screening, key=lambda row: (row["screening_score"] is None,
                                              -(row["screening_score"] or 0), row["lake_id"]))


def evaluate_labels(rows, labels):
    """Compare classifiers with pre-cutoff features and out-of-basin validation."""
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    by_lake = {}
    for row in sorted(rows, key=lambda row: row["observation_date"]):
        by_lake.setdefault(row["lake_id"], []).append(row)
    examples, horizon_days = [], set()
    for lake_id, label in _index(labels).items():
        cutoff = date.fromisoformat(label["cutoff_date"])
        end = date.fromisoformat(label["window_end"])
        event = date.fromisoformat(label["event_date"]) if label.get("event_date") else None
        outcome = str(label.get("outcome", "")).strip()
        if outcome not in {"0", "1"} or end <= cutoff:
            raise ValueError(f"Invalid outcome or prediction window for {lake_id}")
        if outcome == "1" and (event is None or not cutoff < event <= end):
            raise ValueError(f"Positive label for {lake_id} requires an event date within its outcome window")
        if outcome == "0" and (event is not None or str(label.get("coverage_verified")).lower() not in {"true", "1"}):
            raise ValueError(f"Negative label for {lake_id} requires explicit coverage_verified and no event date")
        eligible = [row for row in by_lake.get(lake_id, ()) if row["observation_date"] <= cutoff.isoformat()]
        if eligible:
            selected = eligible[-1]
            if not selected["basin_id"]:
                raise ValueError(f"Matched example {lake_id} requires basin_id for grouped validation")
            examples.append((selected, int(outcome)))
            horizon_days.add((end - cutoff).days)
    if len(horizon_days) > 1:
        raise ValueError("Use one outcome window duration for all matched examples")
    target = [outcome for _, outcome in examples]
    groups = [row["basin_id"] for row, _ in examples]
    counts = {"positive": target.count(1), "negative": target.count(0), "basins": len(set(groups))}
    if min(counts["positive"], counts["negative"]) < 10 or counts["basins"] < 3:
        return {"status": "insufficient matched labels", **counts}
    fields = [field for field in MODEL_FIELDS if any(row[field] is not None for row, _ in examples)]
    features = [[row[field] for field in fields] for row, _ in examples]
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    folds = list(splitter.split(features, target, groups))
    if any(len({target[i] for i in indices}) < 2 for fold in folds for indices in fold):
        return {"status": "one class absent in a grouped fold", **counts}
    classifiers = {
        "prevalence_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True),
                                             StandardScaler(), LogisticRegression(class_weight="balanced")),
        "random_forest": make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True),
                                       RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                              random_state=42, class_weight="balanced")),
    }
    metrics = {}
    for name, model in classifiers.items():
        scores = []
        for train, test in folds:
            model.fit([features[i] for i in train], [target[i] for i in train])
            y = [target[i] for i in test]
            predictions = model.predict_proba([features[i] for i in test])[:, 1]
            scores.append({"average_precision": float(average_precision_score(y, predictions)),
                           "roc_auc": float(roc_auc_score(y, predictions))})
        metrics[name] = scores
    return {"status": "evaluated", **counts, "features": fields, "outcome_window_days": horizon_days.pop(),
            "validation": "three stratified folds with independent basins", "fold_metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lakes", type=Path, required=True, help="CSV or tracked GeoJSON")
    parser.add_argument("--terrain", type=Path)
    parser.add_argument("--climate", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path, default=Path("susceptibility.json"))
    args = parser.parse_args()
    try:
        rows = load_lake_features(read_rows(args.lakes), read_rows(args.terrain) if args.terrain else (),
                                  read_rows(args.climate) if args.climate else ())
        screening = screen_lakes(rows)
        evaluation = evaluate_labels(rows, read_rows(args.labels)) if args.labels else {"status": "labels unavailable"}
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    payload = {
        "method": "Uncalibrated screening indicators, equally weighted across available inputs. "
                  "At least two indicators are required. Scores identify review priorities only.",
        "screening_ranges": RULES, "records": screening, "observations": rows, "supervised_evaluation": evaluation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Screened {len(screening)} lakes. Supervised evaluation: {evaluation['status']}.")


if __name__ == "__main__":
    main()
