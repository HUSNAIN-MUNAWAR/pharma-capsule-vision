from pathlib import Path


def test_dashboard_status_describes_static_evidence_console() -> None:
    html = (Path(__file__).parents[1] / "web" / "index.html").read_text(encoding="utf-8")

    assert "Console nominal" in html
    assert "Evidence package ready" in html
    assert "Console online" in html
    assert "Inference service ready" not in html
    assert "Pipeline online" not in html


def test_dashboard_handles_failed_video_sources_truthfully() -> None:
    root = Path(__file__).parents[1]
    html = (root / "web" / "index.html").read_text(encoding="utf-8")
    script = (root / "web" / "app.js").read_text(encoding="utf-8")

    assert 'id="videoError"' in html
    assert 'id="retryButton"' in html
    assert 'role="alert"' in html
    assert 'video.addEventListener("error", setVideoError)' in script
    assert "SOURCE UNAVAILABLE" in script
    assert "playButton.disabled = true" in script
    assert "restartButton.disabled = true" in script
    assert "video.load()" in script
