import argparse
from base64 import b64encode
import json
from pathlib import Path

from flask import Flask, jsonify, render_template, send_from_directory


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "runs" / "baseline"
REFERENCE = ROOT / "reference" / "south_lhonak.geojson"
DEFAULT_BUNDLE = ROOT / "runs" / "case-study"
COMPARISON = ROOT / "runs" / "south_lhonak_comparison.json"
COMPARISON_IMAGE = COMPARISON.with_suffix(".png")


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def study_data(bundle):
    empty = {"type": "FeatureCollection", "features": []}
    baseline = read_json(BASELINE / "metrics.json", {})
    return {
        "reference": read_json(REFERENCE, empty),
        "lakes": read_json(bundle / "lakes.geojson", empty),
        "susceptibility": read_json(bundle / "susceptibility.json", {}),
        "exposure": read_json(bundle / "exposure.geojson", empty),
        "reference_exposure": read_json(ROOT / "reference" / "south_lhonak_exposure.geojson", empty),
        "provenance": read_json(bundle / "provenance.json", {}),
        "model": baseline.get("test", {}),
        "model_preview": (BASELINE / "test_preview.png").is_file(),
    }


def create_app(bundle=DEFAULT_BUNDLE):
    app = Flask(__name__)
    app.jinja_env.trim_blocks = True
    app.jinja_env.lstrip_blocks = True
    bundle = Path(bundle).resolve()

    @app.get("/")
    def index():
        return render_template("dashboard.html", comparison=read_json(COMPARISON, {}),
                               comparison_src="/satellite-comparison.png" if COMPARISON_IMAGE.is_file() else "")

    @app.get("/api/study")
    def study():
        return jsonify(study_data(bundle))

    @app.get("/model-preview.png")
    def model_preview():
        return send_from_directory(BASELINE, "test_preview.png")

    @app.get("/satellite-comparison.png")
    def satellite_comparison():
        return send_from_directory(COMPARISON_IMAGE.parent, COMPARISON_IMAGE.name)

    return app


def export_dashboard(app, bundle, output):
    data = study_data(bundle)
    comparison = read_json(COMPARISON, {})
    comparison_src = ""
    if COMPARISON_IMAGE.is_file():
        comparison_src = "data:image/png;base64," + b64encode(COMPARISON_IMAGE.read_bytes()).decode("ascii")
    preview_src = ""
    if data["model_preview"]:
        preview = b64encode((BASELINE / "test_preview.png").read_bytes()).decode("ascii")
        preview_src = f"data:image/png;base64,{preview}"
    with app.app_context():
        document = render_template(
            "dashboard.html", study=data, preview_src=preview_src, comparison=comparison,
            comparison_src=comparison_src,
            stylesheet=(ROOT / "static" / "dashboard.css").read_text(encoding="utf-8"),
            script=(ROOT / "static" / "dashboard.js").read_text(encoding="utf-8"),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the glacial lake research dashboard locally.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--export", type=Path, help="Write a standalone HTML dashboard with embedded data")
    args = parser.parse_args()
    if args.export:
        export_dashboard(create_app(args.bundle), args.bundle, args.export)
    else:
        create_app(args.bundle).run(host="127.0.0.1", port=args.port)
