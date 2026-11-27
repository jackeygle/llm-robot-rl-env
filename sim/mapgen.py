"""Random map generation for the 2D navigation task.

Every evaluation draws fresh maps from a seed, so a controller cannot memorise a
path. Maps are built in a canonical frame (start on the left, goal on the right),
then one of the 8 symmetries of the square is applied, so start/goal can face any
side. Each map is checked for solvability with A* on an inflated occupancy grid;
the A* path length is kept as the reference for step efficiency.

Seed ranges are disjoint per split (train / test), which later lets us claim that
test maps were never seen during training.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, replace

import numpy as np

# Disjoint seed ranges per split. Map seeds for a split are SPLIT_BASE + i.
SPLIT_BASE = {"train": 0, "dev": 10_000_000, "test": 20_000_000}
SPLIT_SIZE = 10_000_000


def split_seeds(split: str, n: int, offset: int = 0) -> list[int]:
    base = SPLIT_BASE[split]
    if offset + n > SPLIT_SIZE:
        raise ValueError("seed range overflow")
    return [base + offset + i for i in range(n)]


def seed_split(seed: int) -> str:
    for name, base in SPLIT_BASE.items():
        if base <= seed < base + SPLIT_SIZE:
            return name
    raise ValueError(f"seed {seed} belongs to no split")


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    r: float


@dataclass(frozen=True)
class Box:
    """Axis-aligned box given by centre and half sizes."""
    x: float
    y: float
    hx: float
    hy: float


@dataclass(frozen=True)
class MapConfig:
    """Difficulty knobs. Units are metres."""
    arena: float = 10.0
    robot_radius: float = 0.2
    goal_radius: float = 0.3
    n_circles: int = 0
    n_boxes: int = 0
    circle_r: tuple[float, float] = (0.25, 0.6)
    box_half: tuple[float, float] = (0.2, 0.8)
    u_trap: bool = False            # U-shaped wall opening towards the start
    corridor_gap: float | None = None  # wall(s) across the arena, each with one gap of this width
    n_walls: int = 1                # 1 or 2 walls when corridor_gap is set (2 = staggered gaps)
    blocker: bool = False           # one disc right on the start-goal line
    blocker_radius: tuple[float, float] = (0.8, 1.3)
    line_clearance: float | None = None  # keep scattered obstacles this far from the start-goal segment
    sensing_range: float | None = None  # None = the controller sees every obstacle
    start_clearance: float = 0.6    # free radius kept around start and goal


@dataclass(frozen=True)
class MapSpec:
    seed: int
    cfg: MapConfig
    start: tuple[float, float]
    goal: tuple[float, float]
    circles: tuple[Circle, ...]
    boxes: tuple[Box, ...]
    shortest_path: float = field(default=float("nan"))  # A* length, metres
    start_heading: float = 0.0      # radians, used by the differential-drive robot


# Difficulty presets used for demos and tests; the task suite (step 4) defines its own.
PRESETS: dict[str, MapConfig] = {
    "open": MapConfig(),
    "sparse": MapConfig(n_circles=3, n_boxes=2),
    "dense": MapConfig(n_circles=8, n_boxes=7),
    "corridor": MapConfig(n_circles=3, n_boxes=2, corridor_gap=0.9),
    "u_trap": MapConfig(n_circles=2, n_boxes=1, u_trap=True),
    "dense_limited": MapConfig(n_circles=8, n_boxes=7, sensing_range=1.5),
}


# ---------------------------------------------------------------- geometry
def surface_distance(px, py, circles, boxes) -> np.ndarray:
    """Distance from points (arrays px, py) to the nearest obstacle surface (<0 inside)."""
    d = np.full(np.shape(px), np.inf)
    for c in circles:
        d = np.minimum(d, np.hypot(px - c.x, py - c.y) - c.r)
    for b in boxes:
        qx = np.abs(px - b.x) - b.hx
        qy = np.abs(py - b.y) - b.hy
        outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
        inside = np.minimum(np.maximum(qx, qy), 0)
        d = np.minimum(d, outside + inside)
    return d


LIDAR_BEAMS = 36          # one beam every 10 degrees, world frame, beam 0 along +x, counter-clockwise
LIDAR_MAX_RANGE = 5.0     # metres; limited-sensing tasks use their sensing range instead


def lidar_scan(px: float, py: float, circles, boxes, arena: float,
               n_beams: int = LIDAR_BEAMS, max_range: float = LIDAR_MAX_RANGE) -> np.ndarray:
    """Distance from (px, py) along each beam to the first obstacle surface or arena wall, capped at max_range."""
    ang = np.arange(n_beams) * (2 * np.pi / n_beams)
    dx, dy = np.cos(ang), np.sin(ang)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 0, (arena - px) / dx, np.where(dx < 0, -px / dx, np.inf))
        ty = np.where(dy > 0, (arena - py) / dy, np.where(dy < 0, -py / dy, np.inf))
    t = np.minimum(tx, ty)
    if circles:
        c = np.array([(o.x, o.y, o.r) for o in circles])
        ox, oy = px - c[:, 0, None], py - c[:, 1, None]          # (n_obs, 1)
        b = ox * dx + oy * dy                                      # (n_obs, n_beams)
        cc = ox ** 2 + oy ** 2 - c[:, 2, None] ** 2
        disc = b ** 2 - cc
        hit = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
        hit = np.where(cc <= 0, 0.0, np.where(hit >= 0, hit, np.inf))  # inside -> 0, behind -> miss
        t = np.minimum(t, hit.min(axis=0))
    if boxes:
        bx = np.array([(o.x - o.hx, o.x + o.hx, o.y - o.hy, o.y + o.hy) for o in boxes])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1x, t2x = (bx[:, 0, None] - px) / dx, (bx[:, 1, None] - px) / dx
            t1y, t2y = (bx[:, 2, None] - py) / dy, (bx[:, 3, None] - py) / dy
        tminx, tmaxx = np.minimum(t1x, t2x), np.maximum(t1x, t2x)
        tminy, tmaxy = np.minimum(t1y, t2y), np.maximum(t1y, t2y)
        # rays parallel to an axis: inside the slab -> unbounded, outside -> miss
        inx = (bx[:, 0, None] <= px) & (px <= bx[:, 1, None])
        iny = (bx[:, 2, None] <= py) & (py <= bx[:, 3, None])
        tminx = np.where(dx == 0, np.where(inx, -np.inf, np.inf), tminx)
        tmaxx = np.where(dx == 0, np.where(inx, np.inf, -np.inf), tmaxx)
        tminy = np.where(dy == 0, np.where(iny, -np.inf, np.inf), tminy)
        tmaxy = np.where(dy == 0, np.where(iny, np.inf, -np.inf), tmaxy)
        tn, tf = np.maximum(tminx, tminy), np.minimum(tmaxx, tmaxy)
        hit = np.where((tf >= tn) & (tf >= 0), np.maximum(tn, 0.0), np.inf)
        t = np.minimum(t, hit.min(axis=0))
    return np.minimum(t, max_range)


def _symmetry(k: int, arena: float):
    """One of the 8 symmetries of the square [0, arena]^2 (k in 0..7)."""
    c = arena / 2

    def pt(x, y):
        u, v = x - c, y - c
        for _ in range(k % 4):
            u, v = -v, u
        if k >= 4:
            u = -u
        return (u + c, v + c)

    swap = (k % 4) % 2 == 1  # 90 / 270 degree rotation swaps box half sizes
    return pt, swap


# ---------------------------------------------------------------- A*
SOLVABLE_MARGIN = 0.08  # clearance beyond the robot radius that every generated map must offer


def astar_length(spec: MapSpec, res: float = 0.1, margin: float = SOLVABLE_MARGIN) -> float | None:
    """Shortest collision-free path length on an inflated 8-connected grid, or None."""
    cfg = spec.cfg
    n = int(round(cfg.arena / res))
    centres = (np.arange(n) + 0.5) * res
    gx, gy = np.meshgrid(centres, centres, indexing="ij")
    infl = cfg.robot_radius + margin
    free = surface_distance(gx, gy, spec.circles, spec.boxes) > infl
    free &= (gx > infl) & (gx < cfg.arena - infl) & (gy > infl) & (gy < cfg.arena - infl)

    def cell(p):
        return (min(n - 1, int(p[0] / res)), min(n - 1, int(p[1] / res)))

    s, g = cell(spec.start), cell(spec.goal)
    if not (free[s] and free[g]):
        return None
    moves = [(dx, dy, res * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    best = {s: 0.0}
    heap = [(0.0, 0.0, s)]
    while heap:
        _, cost, (i, j) = heapq.heappop(heap)
        if (i, j) == g:
            return cost
        if cost > best.get((i, j), math.inf):
            continue
        for dx, dy, step in moves:
            a, b = i + dx, j + dy
            if not (0 <= a < n and 0 <= b < n and free[a, b]):
                continue
            if dx and dy and not (free[i + dx, j] and free[i, j + dy]):
                continue  # no corner cutting
            nc = cost + step
            if nc < best.get((a, b), math.inf):
                best[(a, b)] = nc
                h = res * math.hypot(a - g[0], b - g[1])
                heapq.heappush(heap, (nc + h, nc, (a, b)))
    return None


# ---------------------------------------------------------------- generation
def _canonical(rng: np.random.Generator, cfg: MapConfig):
    A = cfg.arena
    start = (rng.uniform(0.6, 2.0), rng.uniform(0.8, A - 0.8))
    goal = (rng.uniform(A - 2.0, A - 0.6), rng.uniform(0.8, A - 0.8))
    circles: list[Circle] = []
    boxes: list[Box] = []

    if cfg.u_trap:
        # U opening towards the start, centred between start and goal.
        cx = rng.uniform(4.0, 6.0)
        cy = float(np.clip((start[1] + goal[1]) / 2 + rng.uniform(-0.5, 0.5), 2.5, A - 2.5))
        w = rng.uniform(1.8, 2.6)  # inner width
        depth = rng.uniform(1.5, 2.3)
        t = 0.15  # wall half thickness
        back_x = cx + depth / 2
        boxes.append(Box(back_x, cy, t, w / 2 + 2 * t))
        for sgn in (-1, 1):
            boxes.append(Box(cx, cy + sgn * (w / 2 + t), depth / 2, t))
        # Put the goal right behind the U so the straight line runs into it.
        goal = (float(np.clip(back_x + rng.uniform(1.2, 2.5), back_x + 1.0, A - 0.6)),
                float(np.clip(cy + rng.uniform(-0.6, 0.6), 0.8, A - 0.8)))
        start = (start[0], float(np.clip(cy + rng.uniform(-0.6, 0.6), 0.8, A - 0.8)))

    if cfg.corridor_gap is not None:
        g = cfg.corridor_gap
        if cfg.n_walls == 1:
            walls = [(rng.uniform(3.5, 6.5), rng.uniform(1.0 + g / 2, A - 1.0 - g / 2))]
        else:  # two walls whose gaps are far apart, so there is no straight run through both
            c1 = rng.uniform(1.0 + g / 2, A / 2 - 1.0)
            c2 = rng.uniform(A / 2 + 1.0, A - 1.0 - g / 2)
            if rng.random() < 0.5:
                c1, c2 = c2, c1
            walls = [(rng.uniform(3.0, 3.8), c1), (rng.uniform(6.2, 7.0), c2)]
        t = 0.15
        for wx, gap_c in walls:
            lo, hi = gap_c - g / 2, gap_c + g / 2
            boxes.append(Box(wx, lo / 2, t, lo / 2))
            boxes.append(Box(wx, (hi + A) / 2, t, (A - hi) / 2))

    if cfg.blocker:
        mx, my = (start[0] + goal[0]) / 2, (start[1] + goal[1]) / 2
        circles.append(Circle(mx + rng.uniform(-0.5, 0.5), my + rng.uniform(-0.3, 0.3), rng.uniform(*cfg.blocker_radius)))

    def clear(x, y, extent):
        for p in (start, goal):
            if math.hypot(x - p[0], y - p[1]) < extent + cfg.start_clearance + cfg.robot_radius:
                return False
        if cfg.line_clearance is not None:
            sx, sy = start
            dx, dy = goal[0] - sx, goal[1] - sy
            u = max(0.0, min(1.0, ((x - sx) * dx + (y - sy) * dy) / (dx * dx + dy * dy)))
            if math.hypot(x - sx - u * dx, y - sy - u * dy) < extent + cfg.line_clearance:
                return False
        return True

    placed, tries = 0, 0
    while placed < cfg.n_circles and tries < 500:
        tries += 1
        r = rng.uniform(*cfg.circle_r)
        x, y = rng.uniform(r, A - r), rng.uniform(r, A - r)
        if clear(x, y, r):
            circles.append(Circle(x, y, r))
            placed += 1
    placed, tries = 0, 0
    while placed < cfg.n_boxes and tries < 500:
        tries += 1
        hx, hy = rng.uniform(*cfg.box_half), rng.uniform(*cfg.box_half)
        x, y = rng.uniform(hx, A - hx), rng.uniform(hy, A - hy)
        if clear(x, y, math.hypot(hx, hy)):
            boxes.append(Box(x, y, hx, hy))
            placed += 1
    return start, goal, circles, boxes


def generate_map(seed: int, cfg: MapConfig, max_attempts: int = 50) -> MapSpec:
    """Deterministic in (seed, cfg). Retries until the map is solvable."""
    rng = np.random.default_rng(seed)
    for _ in range(max_attempts):
        start, goal, circles, boxes = _canonical(rng, cfg)
        pt, swap = _symmetry(int(rng.integers(8)), cfg.arena)
        r6 = lambda v: round(float(v), 6)  # noqa: E731  (stable text form for MJCF)
        spec = MapSpec(
            seed=seed, cfg=cfg,
            start=tuple(map(r6, pt(*start))), goal=tuple(map(r6, pt(*goal))),
            circles=tuple(Circle(*map(r6, pt(c.x, c.y)), r6(c.r)) for c in circles),
            boxes=tuple(Box(*map(r6, pt(b.x, b.y)), *((r6(b.hy), r6(b.hx)) if swap else (r6(b.hx), r6(b.hy))))
                        for b in boxes),
        )
        length = astar_length(spec)
        if length is not None:
            heading = float(np.random.default_rng([seed, 1]).uniform(-math.pi, math.pi))
            return replace(spec, shortest_path=length, start_heading=round(heading, 6))
    raise RuntimeError(f"no solvable map for seed {seed} after {max_attempts} attempts")
