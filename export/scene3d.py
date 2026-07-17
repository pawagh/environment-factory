"""3D export: the same EnvironmentSpec, extruded.

Two artifacts per spec:
- <name>_3d.html: a three.js scene (walls extruded, entities as primitives,
  first-person camera at the player spawn). Open it in a browser.
- preview_3d.png: a first-person frame rendered locally by a small software
  raycaster, so the repo carries the exact view a vision policy would
  observe without needing a browser.

The scene is deliberately un-navigated. Navigating it requires a vision
policy, which is precisely the GeneralIntuitionPolicy socket in
policy/gi_policy.py. This module proves the spec is engine-agnostic; it
does not pretend to be a 3D engine.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from engine.world import COVER, GOAL_ZONE, HAZARD, WALL
from generator.spec import EnvironmentSpec

WALL_COLOR = np.array([150, 150, 168], dtype=np.float32)
COVER_COLOR = np.array([140, 120, 80], dtype=np.float32)
DOOR_COLOR = np.array([170, 115, 45], dtype=np.float32)
FLOOR_COLOR = np.array([52, 52, 60], dtype=np.float32)
HAZARD_COLOR = np.array([190, 55, 55], dtype=np.float32)
GOAL_COLOR = np.array([55, 180, 105], dtype=np.float32)
SKY_COLOR = np.array([24, 26, 34], dtype=np.float32)

ENTITY_COLORS_3D = {
    "pickup": (255, 210, 60),
    "key": (255, 250, 140),
    "enemy_patrol": (235, 90, 60),
    "hazard_zone": (200, 60, 60),
}


def export_scene(spec: EnvironmentSpec, out_dir: str | Path = "export") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    heading = best_heading(spec)   # face open space instead of the nearest wall
    html_path = out_dir / f"{spec.name}_3d.html"
    html_path.write_text(_threejs_html(spec, heading))
    png_path = out_dir / "preview_3d.png"
    Image.fromarray(render_first_person(spec, heading=heading)).save(png_path)
    return html_path


def best_heading(spec: EnvironmentSpec, samples: int = 16) -> float:
    """Camera orientation with the longest mean view, spawning face-first
    into a cover block makes a useless preview."""
    grid = np.asarray(spec.grid)
    h, w = grid.shape
    player = next(e for e in spec.entities if e["type"] == "player")
    px, py = float(player["pos"][0]), float(player["pos"][1])

    def solid(tx: int, ty: int) -> int:
        if not (0 <= ty < h and 0 <= tx < w):
            return 1
        return 1 if int(grid[ty, tx]) in (WALL, COVER) else 0

    best, best_score = 0.0, -1.0
    for i in range(samples):
        heading = 2 * math.pi * i / samples
        score = 0.0
        for offset in np.linspace(-0.5, 0.5, 7):
            dist, _, _ = _dda(px, py, math.cos(heading + offset),
                              math.sin(heading + offset), solid, max_dist=14.0)
            score += min(dist, 14.0)
        if score > best_score:
            best, best_score = heading, score
    return best


# ------------------------------------------------------- software raycast ----

def render_first_person(spec: EnvironmentSpec, width: int = 640,
                        height: int = 400, fov: float = math.radians(70),
                        heading: float | None = None) -> np.ndarray:
    """First-person frame from the player spawn, classic grid raycast (DDA)
    with floor casting, plus billboard sprites for entities."""
    grid = np.asarray(spec.grid)
    h, w = grid.shape
    player = next(e for e in spec.entities if e["type"] == "player")
    px, py = float(player["pos"][0]), float(player["pos"][1])
    if heading is None:
        heading = float(player.get("props", {}).get("heading", 0.0))
    eye = 0.5  # eye height in tile units; walls are 1 tile tall

    doors = {(int(e["pos"][0]), int(e["pos"][1])): e
             for e in spec.entities if e["type"] == "door"}

    def solid_at(tx: int, ty: int) -> int:
        """0 open, 1 wall, 2 cover, 3 door."""
        if not (0 <= ty < h and 0 <= tx < w):
            return 1
        if (tx, ty) in doors:
            return 3
        t = int(grid[ty, tx])
        if t == WALL:
            return 1
        if t == COVER:
            return 2
        return 0

    img = np.empty((height, width, 3), dtype=np.float32)
    img[: height // 2] = SKY_COLOR
    horizon = height // 2

    # --- floor casting (vectorized per row) --------------------------------
    rows = np.arange(horizon + 1, height)
    row_dist = eye * height / (rows - horizon)          # distance per row
    left = heading - fov / 2
    right = heading + fov / 2
    for row, dist in zip(rows, row_dist):
        xs = px + dist * np.cos(np.linspace(left, right, width))
        ys = py + dist * np.sin(np.linspace(left, right, width))
        txs = np.clip(xs.astype(int), 0, w - 1)
        tys = np.clip(ys.astype(int), 0, h - 1)
        tiles = grid[tys, txs]
        colors = np.where(tiles[:, None] == HAZARD, HAZARD_COLOR,
                          np.where(tiles[:, None] == GOAL_ZONE, GOAL_COLOR,
                                   FLOOR_COLOR))
        shade = 1.0 / (1.0 + dist * 0.15)
        img[row] = colors * shade

    # --- wall casting (DDA per column) --------------------------------------
    depth = np.full(width, np.inf)
    for col in range(width):
        angle = heading + math.atan((2 * col / width - 1) * math.tan(fov / 2))
        dx, dy = math.cos(angle), math.sin(angle)
        dist, kind, side = _dda(px, py, dx, dy, solid_at, max_dist=40.0)
        if kind == 0:
            continue
        # fisheye correction
        dist_c = max(dist * math.cos(angle - heading), 1e-4)
        depth[col] = dist_c
        base = {1: WALL_COLOR, 2: COVER_COLOR, 3: DOOR_COLOR}[kind]
        shade = (0.75 if side else 1.0) / (1.0 + dist_c * 0.08)
        color = np.clip(base * shade, 0, 255)
        # screen row of a point at height z: horizon + (eye - z) * height/dist
        obj_top = 1.0 if kind != 2 else 0.5      # cover is half wall height
        bottom = int(min(height, horizon + eye * height / dist_c))
        top = int(max(0, horizon + (eye - obj_top) * height / dist_c))
        img[top:bottom, col] = color

    # --- entity billboards (far to near, z-tested per column) ---------------
    entities = [e for e in spec.entities
                if e["type"] in ENTITY_COLORS_3D]
    def cam_depth(e):
        return (e["pos"][0] - px) * math.cos(heading) + \
               (e["pos"][1] - py) * math.sin(heading)
    for e in sorted(entities, key=cam_depth, reverse=True):
        _draw_billboard(img, depth, e, px, py, heading, fov, width, height,
                        horizon, eye)

    return np.clip(img, 0, 255).astype(np.uint8)


def _dda(px: float, py: float, dx: float, dy: float, solid_at,
         max_dist: float):
    """Grid DDA; returns (distance, kind, hit_on_y_side)."""
    tx, ty = int(px), int(py)
    delta_x = abs(1.0 / dx) if dx else float("inf")
    delta_y = abs(1.0 / dy) if dy else float("inf")
    step_x = 1 if dx > 0 else -1
    step_y = 1 if dy > 0 else -1
    side_x = ((tx + 1 - px) if dx > 0 else (px - tx)) * delta_x
    side_y = ((ty + 1 - py) if dy > 0 else (py - ty)) * delta_y
    dist = 0.0
    side = False
    while dist < max_dist:
        if side_x < side_y:
            dist = side_x
            side_x += delta_x
            tx += step_x
            side = False
        else:
            dist = side_y
            side_y += delta_y
            ty += step_y
            side = True
        kind = solid_at(tx, ty)
        if kind:
            return dist, kind, side
    return max_dist, 0, side


def _draw_billboard(img, depth, entity, px, py, heading, fov, width, height,
                    horizon, eye) -> None:
    ex, ey = float(entity["pos"][0]), float(entity["pos"][1])
    rel_x, rel_y = ex - px, ey - py
    # camera space: forward along heading
    fwd = rel_x * math.cos(heading) + rel_y * math.sin(heading)
    lat = -rel_x * math.sin(heading) + rel_y * math.cos(heading)
    if fwd < 0.2:
        return
    col = int((lat / (fwd * math.tan(fov / 2)) + 1) * width / 2)
    radius = float(entity.get("radius", 0.35))
    size = int(radius * 2 / fwd * height * eye * 1.6)
    if size < 1:
        return
    color = np.array(ENTITY_COLORS_3D[entity["type"]], dtype=np.float32)
    color = color / (1.0 + fwd * 0.08)
    bottom = int(horizon + eye * height / fwd)
    top = max(0, bottom - size)
    for c in range(max(0, col - size // 2), min(width, col + size // 2)):
        if fwd < depth[c]:
            # rounded silhouette: shrink column height near the edges
            frac = abs(c - col) / max(1, size / 2)
            column_top = top + int((size / 2) * frac * frac)
            img[column_top:bottom, c] = color


# ------------------------------------------------------------ three.js -----

def _threejs_html(spec: EnvironmentSpec, heading: float | None = None) -> str:
    grid = np.asarray(spec.grid)
    h, w = grid.shape
    boxes, floors = [], []
    for ty in range(h):
        for tx in range(w):
            t = int(grid[ty, tx])
            if t == WALL:
                boxes.append({"x": tx + 0.5, "z": ty + 0.5, "h": 1.0,
                              "color": "#9696a8"})
            elif t == COVER:
                boxes.append({"x": tx + 0.5, "z": ty + 0.5, "h": 0.5,
                              "color": "#8c7850"})
            elif t == HAZARD:
                floors.append({"x": tx + 0.5, "z": ty + 0.5, "color": "#be3737"})
            elif t == GOAL_ZONE:
                floors.append({"x": tx + 0.5, "z": ty + 0.5, "color": "#37b469"})

    player = next(e for e in spec.entities if e["type"] == "player")
    if heading is None:
        heading = float(player.get("props", {}).get("heading", 0.0))
    entities = [e for e in spec.entities if e["type"] != "player"]

    scene = {"width": w, "height": h, "boxes": boxes, "floors": floors,
             "entities": entities,
             "camera": {"x": player["pos"][0], "z": player["pos"][1],
                        "heading": heading},
             "name": spec.name, "prompt": spec.prompt}

    return _HTML_TEMPLATE.replace("__SCENE_JSON__", json.dumps(scene))


_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>EnvironmentSpec 3D export</title>
<style>body { margin: 0; background: #181a22; } #note { position: fixed;
top: 10px; left: 10px; color: #ccc; font: 13px monospace; max-width: 46em; }</style>
</head>
<body>
<div id="note"></div>
<script type="importmap">{ "imports": { "three":
"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js" } }</script>
<script type="module">
import * as THREE from 'three';
const S = __SCENE_JSON__;
document.getElementById('note').textContent =
  S.name + ', "' + S.prompt + '", first-person camera at the player spawn. ' +
  'Deliberately un-navigated: navigating it requires a vision policy ' +
  '(policy/gi_policy.py).';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x181a22);
scene.fog = new THREE.Fog(0x181a22, 4, 30);

const camera = new THREE.PerspectiveCamera(70, innerWidth / innerHeight, 0.1, 100);
camera.position.set(S.camera.x, 0.5, S.camera.z);
camera.lookAt(S.camera.x + Math.cos(S.camera.heading), 0.5,
              S.camera.z + Math.sin(S.camera.heading));

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const sun = new THREE.DirectionalLight(0xffffff, 1.0);
sun.position.set(S.width / 2, 10, S.height / 2);
scene.add(sun);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(S.width, S.height),
  new THREE.MeshLambertMaterial({ color: 0x34343c }));
floor.rotation.x = -Math.PI / 2;
floor.position.set(S.width / 2, 0, S.height / 2);
scene.add(floor);

for (const b of S.boxes) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, b.h, 1),
    new THREE.MeshLambertMaterial({ color: b.color }));
  mesh.position.set(b.x, b.h / 2, b.z);
  scene.add(mesh);
}
for (const f of S.floors) {
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1),
    new THREE.MeshLambertMaterial({ color: f.color }));
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.set(f.x, 0.02, f.z);
  scene.add(mesh);
}
const entityStyle = {
  pickup:       { color: 0xffd23c, geo: () => new THREE.OctahedronGeometry(0.25) },
  key:          { color: 0xfffa8c, geo: () => new THREE.OctahedronGeometry(0.22) },
  door:         { color: 0xaa732d, geo: () => new THREE.BoxGeometry(0.9, 1, 0.25) },
  enemy_patrol: { color: 0xeb5a3c, geo: () => new THREE.ConeGeometry(0.3, 0.8, 12) },
  hazard_zone:  { color: 0xc83c3c, geo: () => new THREE.CylinderGeometry(0.6, 0.6, 0.05, 16) },
};
for (const e of S.entities) {
  const style = entityStyle[e.type];
  if (!style) continue;
  const mesh = new THREE.Mesh(style.geo(),
    new THREE.MeshLambertMaterial({ color: style.color }));
  mesh.position.set(e.pos[0], 0.4, e.pos[1]);
  scene.add(mesh);
}
renderer.render(scene, camera);
</script>
</body>
</html>
"""
