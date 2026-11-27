"""Top-down matplotlib rendering: maps, trajectories, and GIF animations."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from .mapgen import MapSpec  # noqa: E402
from .world import EpisodeResult  # noqa: E402

STATUS_COLOR = {"reached": "#1a9850", "collision": "#d73027", "timeout": "#fc8d59",
                "invalid_action": "#7b3294", "controller_error": "#7b3294"}


def draw_map(ax, spec: MapSpec, title: str | None = None) -> None:
    A = spec.cfg.arena
    ax.set_xlim(0, A)
    ax.set_ylim(0, A)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for c in spec.circles:
        ax.add_patch(patches.Circle((c.x, c.y), c.r, color="0.45"))
    for b in spec.boxes:
        ax.add_patch(patches.Rectangle((b.x - b.hx, b.y - b.hy), 2 * b.hx, 2 * b.hy, color="0.45"))
    if spec.cfg.sensing_range is not None:
        ax.add_patch(patches.Circle(spec.start, spec.cfg.sensing_range, fill=False, ls=":", color="0.3"))
    ax.plot(*spec.start, "o", color="#2166ac", ms=7)
    ax.add_patch(patches.Circle(spec.goal, spec.cfg.goal_radius, color="#d73027", alpha=0.35))
    ax.plot(*spec.goal, "*", color="#d73027", ms=11)
    if title:
        ax.set_title(title, fontsize=9)


def draw_result(ax, res: EpisodeResult, label: str, color: str | None = None, ls: str = "-") -> None:
    c = color or STATUS_COLOR.get(res.status, "k")
    t = res.trajectory
    ax.plot(t[:, 0], t[:, 1], ls, color=c, lw=1.6, label=f"{label}: {res.status} ({res.steps})")


def save_grid(rows: list[tuple[MapSpec, str, list[tuple[str, EpisodeResult]]]], path: str, ncols: int = 4) -> None:
    n = len(rows)
    nr = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nr, ncols, figsize=(3.2 * ncols, 3.4 * nr), squeeze=False)
    styles = ["-", "--", ":"]
    for ax, (spec, title, results) in zip(axes.flat, rows):
        draw_map(ax, spec, title)
        for i, (label, res) in enumerate(results):
            draw_result(ax, res, label, ls=styles[i % len(styles)])
        if results:
            ax.legend(fontsize=6, loc="lower left", framealpha=0.8)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_gif(spec: MapSpec, res: EpisodeResult, path: str, title: str = "", fps: int = 20, max_frames: int = 150) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    draw_map(ax, spec, title)
    traj = res.trajectory
    stride = max(1, len(traj) // max_frames)
    frames = list(range(0, len(traj), stride)) + [len(traj) - 1]
    line, = ax.plot([], [], "-", color="#2166ac", lw=1.4)
    robot = patches.Circle(traj[0], spec.cfg.robot_radius, color="#2166ac", alpha=0.85)
    ax.add_patch(robot)
    label = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=8,
                    bbox=dict(fc="white", alpha=0.7, lw=0))

    def update(k):
        line.set_data(traj[: k + 1, 0], traj[: k + 1, 1])
        robot.center = traj[k]
        done = k == len(traj) - 1
        label.set_text(f"step {k}" + (f"  -> {res.status}" if done else ""))
        return line, robot, label

    anim = FuncAnimation(fig, update, frames=frames, blit=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
