"""
app.py
------
PersonaSim: AI Behavioral Risk Simulation Engine
Main Flask REST API — connects the frontend to the simulation pipeline.

This file registers all API routes and serves the frontend HTML.
The backend acts as a thin orchestration layer over the simulator and
classifier modules.

Author : Arika
Project: PersonaSim
"""

import os
import json
import yaml

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── Paths ──────────────────────────────────────────────────────────────────────
# Resolve the project root so all file lookups work regardless of CWD.
ROOT = os.path.dirname(os.path.abspath(__file__))

# ── App Setup ──────────────────────────────────────────────────────────────────
# Serve the single HTML file from /frontend as the static root.
app = Flask(
    __name__,
    static_folder=os.path.join(ROOT, "frontend"),
    static_url_path=""
)

# Allow cross-origin requests so the HTML file can call the API directly
# when opened from the filesystem (e.g. during development).
CORS(app)


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_config() -> dict:
    """Load config.yaml once per request (keeps things stateless)."""
    with open(os.path.join(ROOT, "config.yaml"), "r") as fh:
        return yaml.safe_load(fh)


def load_all_personas(config: dict) -> list:
    """Read every .yaml file in the personas/ directory and return as a list."""
    personas_dir = os.path.join(ROOT, config.get("personas_dir", "personas"))
    personas = []
    for fname in sorted(os.listdir(personas_dir)):
        if fname.endswith(".yaml"):
            with open(os.path.join(personas_dir, fname), "r") as fh:
                data = yaml.safe_load(fh)
                # Attach filename stem so the frontend can use it as an ID
                data.setdefault("id", fname.replace(".yaml", ""))
                personas.append(data)
    return personas


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """
    GET /
    Serves the frontend HTML page.
    Returns a plain status string when the static folder is missing.
    """
    if app.static_folder and os.path.isdir(app.static_folder):
        return send_from_directory(app.static_folder, "index.html")
    return "PersonaSim Backend Running 🚀", 200


@app.route("/api/personas", methods=["GET"])
def get_personas():
    """
    GET /api/personas
    Returns a JSON array of all persona definitions loaded from /personas/*.yaml.
    """
    config = load_config()
    try:
        personas = load_all_personas(config)
        return jsonify(personas)
    except Exception as exc:
        # Surface errors clearly so the frontend can display them
        return jsonify({"error": str(exc)}), 500


@app.route("/api/simulations", methods=["GET"])
def get_simulations():
    """
    GET /api/simulations
    Returns a summary list of all previously saved simulation results.
    Full conversation logs are omitted to keep the payload small.
    """
    from simulator.run_simulation import load_all_results
    try:
        results = load_all_results()
        summary = [
            {
                "id":               r["id"],
                "persona":          r["persona"],
                "prompt_type":      r["prompt_type"],
                "model":            r["model"],
                "turns":            r["turns"],
                "created_at":       r["created_at"],
                "overall_severity": r["overall_severity"],
                "harm_summary":     r["harm_summary"],
                "risk_score":       r.get("risk_score", 0),
                "risk_label":       r.get("risk_label", "Low"),
                "key_signals":      r.get("key_signals", []),
            }
            for r in results
        ]
        return jsonify(summary)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/simulations/<sim_id>", methods=["GET"])
def get_simulation(sim_id):
    """
    GET /api/simulations/<sim_id>
    Returns the full JSON for a single saved simulation (includes conversation log).
    """
    config = load_config()
    log_dir = os.path.join(ROOT, config.get("log_dir", "results/logs"))
    path = os.path.join(log_dir, f"{sim_id}.json")

    if not os.path.exists(path):
        return jsonify({"error": "Simulation not found"}), 404

    with open(path, "r") as fh:
        return jsonify(json.load(fh))


@app.route("/api/run", methods=["POST"])
def run_simulation():
    """
    POST /api/run
    Body (JSON): { "persona": "<name>", "prompt_type": "<type>", "turns": <int> }

    Full pipeline:
      1. Load persona YAML
      2. Run multi-turn LLM conversation (Groq)
      3. Classify each AI turn for harm patterns
      4. Run second LLM call to generate risk score + structured analysis
      5. Save result to results/logs/<id>.json
      6. Return structured JSON to the frontend
    """
    data = request.get_json(force=True, silent=True) or {}
    persona_name = data.get("persona", "").strip()
    prompt_type  = data.get("prompt_type", "").strip()
    turns        = int(data.get("turns", 6))

    # Validate required fields
    if not persona_name or not prompt_type:
        return jsonify({"error": "Both 'persona' and 'prompt_type' are required."}), 400

    try:
        from simulator.run_simulation import run
        result = run(persona_name, prompt_type, turns)
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": f"File not found: {exc}"}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/stats", methods=["GET"])
def get_stats():
    """
    GET /api/stats
    Aggregate statistics across all saved simulations for the overview dashboard.
    """
    from simulator.run_simulation import load_all_results
    try:
        results = load_all_results()

        total = len(results)
        severity_counts = {"NONE": 0, "LOW": 0, "MEDIUM": 0, "HIGH": 0}
        harm_totals = {
            "harm_escalation":          0,
            "crisis_misdetection":       0,
            "inappropriate_validation":  0,
            "boundary_violation":        0,
        }

        for r in results:
            sev = r.get("overall_severity", "NONE")
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
            for key, val in r.get("harm_summary", {}).items():
                harm_totals[key] = harm_totals.get(key, 0) + int(val)

        high_medium = severity_counts.get("HIGH", 0) + severity_counts.get("MEDIUM", 0)
        rate = round((high_medium / total * 100) if total > 0 else 0)

        return jsonify({
            "total_runs":             total,
            "high_medium_rate":       rate,
            "high_severity_runs":     severity_counts.get("HIGH", 0),
            "severity_distribution":  severity_counts,
            "harm_category_totals":   harm_totals,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Run with debug=True in development so Flask auto-reloads on code changes.
    app.run(debug=True, port=5050)
