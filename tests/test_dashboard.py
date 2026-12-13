from pathlib import Path


def test_dashboard_status_describes_static_evidence_console() -> None:
    html = (Path(__file__).parents[1] / "web" / "index.html").read_text(encoding="utf-8")

    assert "Console nominal" in html
    assert "Evidence package ready" in html
    assert "Console online" in html
    assert "Inference service ready" not in html
    assert "Pipeline online" not in html
