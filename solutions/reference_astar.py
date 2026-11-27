"""Reference controller: grid A* with a clearance cost + pure-pursuit tracking.

* Remembers every obstacle it has seen (needed when sensing range is limited)
  and replans whenever a new one appears or the robot drifts off the path.
* The planner prefers cells far from obstacles, so the path runs down the
  middle of gaps and leaves room for the acceleration-limited robot.
* Speed is reduced near obstacles and before sharp turns, and scaled down
  further when the robot can only accelerate slowly.
* For the differential-drive robot the desired velocity is converted into
  (forward speed, turn rate): turn towards the path first, then drive.
"""
import heapq
import math

import numpy as np

RES = 0.1           # grid resolution [m]
MARGIN = 0.07       # hard clearance beyond the robot radius [m]
SOFT = 0.8          # clearance below which cells get extra cost [m]
SOFT_WEIGHT = 4.0
LOOKAHEAD = 0.4     # pure-pursuit lookahead [m]

state = {"known": {}, "path": None, "idx": 0, "grid": None}


def obstacle_key(o):
    return (o["type"], tuple(o["center"]), o.get("radius"), tuple(o.get("half_size") or ()))


def clearance_field(xs, ys, obstacles, arena):
    d = np.minimum(np.minimum(xs, arena - xs), np.minimum(ys, arena - ys))
    for o in obstacles:
        cx, cy = o["center"]
        if o["type"] == "circle":
            d = np.minimum(d, np.hypot(xs - cx, ys - cy) - o["radius"])
        else:
            hx, hy = o["half_size"]
            qx, qy = np.abs(xs - cx) - hx, np.abs(ys - cy) - hy
            out = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
            d = np.minimum(d, out + np.minimum(np.maximum(qx, qy), 0))
    return d


def plan(start, goal, obstacles, arena, radius):
    for margin in (MARGIN, 0.03):  # fall back to a tighter margin before giving up
        path = plan_with_margin(start, goal, obstacles, arena, radius, margin)
        if path is not None:
            return path
    return None


def plan_with_margin(start, goal, obstacles, arena, radius, margin):
    n = int(round(arena / RES))
    c = (np.arange(n) + 0.5) * RES
    xs, ys = np.meshgrid(c, c, indexing="ij")
    clear = clearance_field(xs, ys, obstacles, arena)
    free = clear > radius + margin
    extra = SOFT_WEIGHT * np.clip((SOFT - (clear - radius)) / SOFT, 0, 1) ** 2
    state["grid"] = (clear, n)

    def cell(p):
        return (min(n - 1, max(0, int(p[0] / RES))), min(n - 1, max(0, int(p[1] / RES))))

    s, g = cell(start), cell(goal)
    free[s] = free[g] = True
    moves = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    best = {s: 0.0}
    parent = {}
    heap = [(0.0, 0.0, s)]
    while heap:
        _, cost, u = heapq.heappop(heap)
        if u == g:
            break
        if cost > best[u]:
            continue
        i, j = u
        for dx, dy, step in moves:
            a, b = i + dx, j + dy
            if not (0 <= a < n and 0 <= b < n) or not free[a, b]:
                continue
            if dx and dy and not (free[i + dx, j] and free[i, j + dy]):
                continue
            nc = cost + step * (1.0 + extra[a, b])
            if nc < best.get((a, b), math.inf):
                best[(a, b)] = nc
                parent[(a, b)] = u
                heapq.heappush(heap, (nc + math.hypot(a - g[0], b - g[1]), nc, (a, b)))
    if g not in parent and g != s:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(parent[cells[-1]])
    cells.reverse()
    pts = [((i + 0.5) * RES, (j + 0.5) * RES) for i, j in cells]
    pts[0], pts[-1] = tuple(start), tuple(goal)
    return pts


def local_clearance(p):
    clear, n = state["grid"]
    i, j = min(n - 1, max(0, int(p[0] / RES))), min(n - 1, max(0, int(p[1] / RES)))
    return float(clear[i, j])


def control(obs):
    p = obs["position"]
    goal = obs["goal"]
    r = obs["robot_radius"]
    # a robot that brakes slowly has to approach turns and obstacles more slowly
    vmax = obs["max_speed"] * min(1.0, math.sqrt(obs["max_accel"] / 2.0))

    new = False
    for o in obs["obstacles"]:
        k = obstacle_key(o)
        if k not in state["known"]:
            state["known"][k] = o
            new = True

    path = state["path"]
    if path is not None:
        # nearest path point at or after the current index
        best_i, best_d = state["idx"], math.inf
        for i in range(state["idx"], min(len(path), state["idx"] + 40)):
            d = math.dist(p, path[i])
            if d < best_d:
                best_i, best_d = i, d
        state["idx"] = best_i
        if best_d > 0.5:
            new = True
    if new or path is None:
        path = plan(p, goal, list(state["known"].values()), obs["arena_size"], r)
        state["path"], state["idx"] = path, 0
        if path is None:
            return (0.0, 0.0)

    # lookahead target; a shorter lookahead near obstacles stops the robot cutting corners
    look = min(LOOKAHEAD, max(0.15, local_clearance(p) - r))
    i = state["idx"]
    while i < len(path) - 1 and math.dist(p, path[i]) < look:
        i += 1
    tx, ty = path[i]
    dx, dy = tx - p[0], ty - p[1]
    d = math.hypot(dx, dy) or 1e-9

    # speed: slow down near obstacles and before turns
    speed = vmax * min(1.0, max(0.35, (local_clearance(p) - r) / 0.5))
    j = min(len(path) - 1, i + 6)
    if j > i:
        ax, ay = tx - p[0], ty - p[1]
        bx, by = path[j][0] - tx, path[j][1] - ty
        na, nb = math.hypot(ax, ay), math.hypot(bx, by)
        if na > 1e-6 and nb > 1e-6:
            cos_turn = (ax * bx + ay * by) / (na * nb)
            speed = min(speed, vmax * max(0.35, 0.5 + 0.5 * cos_turn))
    if obs.get("drive") == "diff":
        err = math.atan2(dy, dx) - obs["heading"]
        err = math.atan2(math.sin(err), math.cos(err))
        w = max(-obs["max_turn_rate"], min(obs["max_turn_rate"], 4.0 * err))
        v = speed * max(0.0, math.cos(err)) ** 2 if abs(err) < 1.2 else 0.0
        return (v, w)
    return (dx / d * speed, dy / d * speed)
