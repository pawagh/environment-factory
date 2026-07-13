"""3D exporter and demo-internals tests (headless, zero API)."""

import os

import numpy as np
import pytest

from export.scene3d import export_scene, render_first_person
from generator.procedural import generate_procedural


@pytest.fixture(scope="module")
def spec():
    return generate_procedural(seed=5, theme="arena", difficulty=0.4)


def test_export_writes_html_and_preview(tmp_path, spec):
    html_path = export_scene(spec, out_dir=tmp_path)
    assert html_path.exists()
    html = html_path.read_text()
    assert "three" in html
    assert spec.name in html
    # camera sits at the player spawn
    player = next(e for e in spec.entities if e["type"] == "player")
    assert f'"x": {player["pos"][0]}' in html
    assert (tmp_path / "preview_3d.png").exists()


def test_first_person_render_shape_and_content(spec):
    frame = render_first_person(spec, width=320, height=200)
    assert frame.shape == (200, 320, 3)
    assert frame.dtype == np.uint8
    # scene is not empty or uniform: walls, floor and sky differ
    assert len(np.unique(frame.reshape(-1, 3), axis=0)) > 10


def test_first_person_render_deterministic(spec):
    a = render_first_person(spec, width=160, height=100)
    b = render_first_person(spec, width=160, height=100)
    assert np.array_equal(a, b)


# ------------------------------------------------------------------ demo ----

def test_parse_refinement_keywords():
    from demo import _parse_refinement
    assert _parse_refinement("make it harder") == ("difficulty", 0.2)
    assert _parse_refinement("way easier please") == ("difficulty", -0.2)
    assert _parse_refinement("add a patrolling enemy") == ("named", "add_enemy")
    assert _parse_refinement("remove the turrets") == ("named", "remove_enemy")
    assert _parse_refinement("flood the left half with hazard") == ("named", "add_hazard")
    assert _parse_refinement("add another gem") == ("named", "add_pickup")
    assert _parse_refinement("more cover") == ("named", "add_cover")
    assert _parse_refinement("build me a castle") is None   # -> full regen


def test_session_runs_and_refines_headless(tmp_path, monkeypatch):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from demo import Session
    session = Session("arena with cover and one enemy", "scripted",
                      cache_dir=str(tmp_path))
    for _ in range(30):
        if session.done:
            break
        session.apply_action(session.compute_action())
    assert session.world.tick > 0

    old_name = session.spec.name
    session.refine("make it harder")
    assert session.world.tick == 0            # episode restarted
    if session.spec.name != old_name:          # accepted mutation
        assert "applied" in session.status
    else:                                      # all candidates rejected
        assert "rejected" in session.status
