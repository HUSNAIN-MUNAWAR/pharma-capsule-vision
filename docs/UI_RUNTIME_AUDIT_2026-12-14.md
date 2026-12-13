# Web/runtime audit — 2026-12-14

## Scope

This was a bounded source-level audit of the dashboard after the provisional 92/100 browser result. The audit stayed within this repository and did not install dependencies, change model artifacts, or modify dataset outputs.

## Finding and fix

`web/index.html` previously displayed **Inference service ready** and **Pipeline online** unconditionally. `scripts/serve_dashboard.py` is a static `SimpleHTTPRequestHandler`; the page does not call the FastAPI `/health` or `/ready` endpoints. Those labels could therefore be read as a live model-readiness assertion when the API was stopped or its checkpoint was unavailable.

The labels now read **Evidence package ready** and **Console online**, which accurately describe what this process can establish. The existing video, metrics, and prediction artifacts remain unchanged.

## Verification

- `pytest -q`: passed, including the dashboard status regression test.
- `ruff check src scripts tests`: passed.
- `ruff format --check src scripts tests`: passed.
- `python -m compileall -q src scripts tests`: passed.
- No browser inspection was performed in this bounded pass; the prior 92/100 provisional browser result is unchanged and no new UI score is claimed.

## Remaining limitation

The dashboard is intentionally an evidence viewer, not a live inference client. A live readiness indicator would require an explicit API integration (and a deliberate same-origin/CORS or proxy contract), which is outside this smallest truthful fix.
