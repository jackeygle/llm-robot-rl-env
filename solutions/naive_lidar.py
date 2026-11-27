"""Naive (lidar): among beams with enough free space, head along the one closest to the goal direction.

About twenty lines and no geometry: the kind of reactive controller a small model can write from the
lidar field alone. Reaches about 3/4 of sparse maps, but under the acceleration limit it skims along
the tangent of a blocking obstacle and clips it (0/20 on the blocker tasks), and it cannot escape
U-traps or find narrow gaps.
"""
import math


def control(obs):
    px, py = obs["position"]
    gx, gy = obs["goal"]
    goal_ang = math.atan2(gy - py, gx - px)
    dist_goal = math.hypot(gx - px, gy - py)
    r = obs["robot_radius"]
    n = len(obs["lidar"])
    best, best_cost = None, 1e9
    lid = obs["lidar"]
    for k in range(n):
        # the robot is 0.4 m wide: a direction is free only if neighbouring beams are free too
        free = min(lid[(k + j) % n] for j in (-2, -1, 0, 1, 2)) - r
        if free < min(0.6, dist_goal):
            continue
        a = 2 * math.pi * k / n
        diff = abs(math.atan2(math.sin(a - goal_ang), math.cos(a - goal_ang)))
        if diff < best_cost:
            best, best_cost = a, diff
    if best is None:
        return (0.0, 0.0)
    nearest = min(obs["lidar"]) - r
    speed = obs["max_speed"] * max(0.3, min(1.0, nearest / 0.8))
    return (speed * math.cos(best), speed * math.sin(best))
