#!/usr/bin/env python3
"""Chronological Workpiece-to-Robot Assignment Connection Sequence Plotter.

Generates:
1. One individual PNG frame per task-assignment change event (in `<out_dir>/frames/`).
2. One multi-panel overview PNG (`<out_dir>/assignment_sequence_overview.png`).

Works standalone on any run directory containing `joint_trajectories.jsonl` and
`events.jsonl`, or can be called directly from `run_isaac_assignment.py`:

    from assignment_pipeline.assignment_plots import export_assignment_sequence_plots
    export_assignment_sequence_plots(run_dir)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch


def _natural_key(text: str) -> Tuple:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", text))


def _short_obj(oid: str) -> str:
    m = re.search(r"(\d+)$", oid)
    return f"W{m.group(1)}" if m else oid


def _short_robot(rid: str) -> str:
    m = re.search(r"c(\d+)_r(\d+)", rid)
    return f"C{m.group(1)}·R{m.group(2)}" if m else rid


def _robot_col(rid: str) -> int:
    m = re.search(r"c(\d+)_r(\d+)", rid)
    return int(m.group(1)) if m else 0


def load_assignment_timeline(
    trajectories_path: Path,
    events_path: Optional[Path] = None,
    change_mode: str = "assign",
) -> Tuple[List[str], List[str], List[dict]]:
    """Parse simulation logs into chronological assignment-change snapshots.

    Args:
        trajectories_path: Path to `joint_trajectories.jsonl`.
        events_path: Optional path to `events.jsonl` for completion/failure annotations.
        change_mode:
            - "assign": emit a snapshot whenever any robot receives a new/reassigned task
              (plus a final completion snapshot if all tasks finish).
            - "all": emit a snapshot on every state change (add, reassign, complete, cancel).
    """
    placed_at: Dict[str, Tuple[float, str, str]] = {}
    failed_task: Dict[str, Tuple[float, str]] = {}
    cancelled_task: Dict[str, Tuple[float, str]] = {}

    if events_path and events_path.exists():
        with events_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                etype = ev.get("event")
                if etype == "PHYSICAL_PLACEMENT_CONFIRMED":
                    placed_at[ev["object_id"]] = (
                        float(ev["time"]),
                        ev.get("robot_id", ""),
                        ev.get("task_id", ""),
                    )
                elif etype == "GRASP_FAILED_IN_REPLAY":
                    failed_task[ev["task_id"]] = (float(ev["time"]), ev.get("reason", "FAILED"))
                elif etype == "TASK_CANCELLED":
                    cancelled_task[ev["task_id"]] = (float(ev["time"]), ev.get("reason", "CANCELLED"))

    frames: Dict[float, Dict[str, Tuple[str, Optional[str], str]]] = defaultdict(dict)
    robot_set = set()
    object_set = set(placed_at.keys())

    with trajectories_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            t = round(float(row["time_s"]), 4)
            rid = row["robot_id"]
            oid = row.get("object_id")
            tid = row.get("task_id") or ""
            phase = row.get("phase") or ""
            robot_set.add(rid)
            if oid:
                object_set.add(oid)
            frames[t][rid] = (tid, oid, phase)

    robots = sorted(robot_set, key=_natural_key)
    objects = sorted(object_set, key=_natural_key)
    times = sorted(frames.keys())

    seen_objects = set()
    prev_map: Dict[str, Tuple[str, str]] = {}
    snapshots: List[dict] = []

    for t in times:
        cur_map: Dict[str, Tuple[str, str]] = {}
        phases: Dict[str, str] = {}
        for rid, (tid, oid, phase) in frames[t].items():
            phases[rid] = phase
            if oid is not None:
                cur_map[rid] = (tid, oid)

        if cur_map == prev_map:
            continue

        added: Dict[str, Tuple[str, str]] = {}
        reassigned: Dict[str, Tuple[str, str]] = {}
        removed: Dict[str, Tuple[str, str, str]] = {}

        for rid, (tid, oid) in cur_map.items():
            if prev_map.get(rid) != (tid, oid):
                if oid in seen_objects:
                    reassigned[rid] = (tid, oid)
                else:
                    added[rid] = (tid, oid)
                seen_objects.add(oid)

        for rid, (tid, oid) in prev_map.items():
            if rid not in cur_map or cur_map[rid] != (tid, oid):
                if oid in placed_at and placed_at[oid][0] <= t + 0.08:
                    reason = "PLACED"
                elif tid in failed_task:
                    reason = failed_task[tid][1]
                elif tid in cancelled_task:
                    reason = cancelled_task[tid][1]
                else:
                    reason = "ENDED"
                removed[rid] = (tid, oid, reason)

        completed_objs = {oid for oid, (pt, _, _) in placed_at.items() if pt <= t + 0.05}
        has_new_assign = bool(added or reassigned)
        is_all_done = len(completed_objs) == len(objects) and len(cur_map) == 0 and len(objects) > 0

        if change_mode == "all" or has_new_assign or (is_all_done and snapshots):
            delta_parts = []
            if added:
                delta_parts.append(f"+{len(added)} new")
            if reassigned:
                delta_parts.append(f"↻{len(reassigned)} reassgn")
            if removed and change_mode == "all":
                n_pl = sum(1 for _, _, r in removed.values() if r == "PLACED")
                n_fl = len(removed) - n_pl
                if n_pl:
                    delta_parts.append(f"✓{n_pl} done")
                if n_fl:
                    delta_parts.append(f"×{n_fl} fail")
            if is_all_done and not delta_parts:
                delta_parts.append(f"✓ All {len(objects)} placed")

            snapshots.append(
                {
                    "step": len(snapshots) + 1,
                    "time_s": t,
                    "active": dict(cur_map),
                    "added": dict(added),
                    "reassigned": dict(reassigned),
                    "removed": dict(removed),
                    "completed": set(completed_objs),
                    "phases": dict(phases),
                    "delta_label": ", ".join(delta_parts) if delta_parts else "init",
                }
            )

        prev_map = cur_map

    return objects, robots, snapshots


def _draw_snapshot_ax(
    ax: plt.Axes,
    snap: dict,
    objects: List[str],
    robots: List[str],
    compact: bool = False,
) -> None:
    """Render one bipartite Workpiece -> Robot assignment snapshot onto `ax`."""
    ax.set_facecolor("#FAFBFD")
    n_obj = max(len(objects), 1)
    n_rob = max(len(robots), 1)

    obj_y = {oid: 1.0 - (i + 0.5) / n_obj for i, oid in enumerate(objects)}
    rob_y = {rid: 1.0 - (i + 0.5) / n_rob for i, rid in enumerate(robots)}

    x_obj = 0.17
    x_rob = 0.83

    col_colors = ["#EEF4FF", "#F2F8F4", "#FFF6EB", "#F5F0FF"]
    col_groups: Dict[int, List[float]] = defaultdict(list)
    for rid in robots:
        col_groups[_robot_col(rid)].append(rob_y[rid])
    step_y = 1.0 / n_rob
    for c_idx, ys in sorted(col_groups.items()):
        y_lo = min(ys) - step_y * 0.44
        y_hi = max(ys) + step_y * 0.44
        rect = FancyBboxPatch(
            (x_rob - 0.095, y_lo),
            0.225,
            y_hi - y_lo,
            boxstyle="round,pad=0.004,rounding_size=0.015",
            facecolor=col_colors[c_idx % len(col_colors)],
            edgecolor="#D5DCE6",
            linewidth=0.6,
            zorder=0,
        )
        ax.add_patch(rect)

    active = snap["active"]
    added = snap["added"]
    reassigned = snap["reassigned"]
    removed = snap["removed"]
    completed = snap["completed"]

    active_objs = {oid for _, oid in active.values()}
    added_objs = {oid for _, oid in added.values()}
    reassgn_objs = {oid for _, oid in reassigned.values()}

    for rid, (tid, oid, reason) in removed.items():
        if oid not in obj_y or rid not in rob_y or reason == "PLACED":
            continue
        ax.plot(
            [x_obj + 0.055, x_rob - 0.075],
            [obj_y[oid], rob_y[rid]],
            color="#D94848",
            linestyle="--",
            linewidth=1.1 if compact else 1.5,
            alpha=0.55,
            zorder=1,
        )

    for rid, (tid, oid) in active.items():
        if oid not in obj_y or rid not in rob_y:
            continue
        if rid in reassigned:
            color, lw, alpha, z = "#E67E22", (1.9 if compact else 2.6), 0.96, 4
        elif rid in added:
            color, lw, alpha, z = "#1B9E77", (1.9 if compact else 2.6), 0.96, 4
        else:
            color, lw, alpha, z = "#3B7DDD", (1.1 if compact else 1.6), 0.62, 2

        ax.annotate(
            "",
            xy=(x_rob - 0.078, rob_y[rid]),
            xytext=(x_obj + 0.058, obj_y[oid]),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.22" if not compact else "-|>,head_length=0.32,head_width=0.16",
                color=color,
                lw=lw,
                alpha=alpha,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=z,
        )

    font_node = 6.2 if compact else 8.8
    for oid in objects:
        y = obj_y[oid]
        if oid in completed:
            fc, ec, tc = "#D4F2E7", "#1B9E77", "#0F5C45"
        elif oid in reassgn_objs:
            fc, ec, tc = "#FDEBD0", "#E67E22", "#8C4A08"
        elif oid in added_objs:
            fc, ec, tc = "#D1F2EB", "#148F77", "#0B5345"
        elif oid in active_objs:
            fc, ec, tc = "#DCEBFF", "#3B7DDD", "#1D4E89"
        else:
            fc, ec, tc = "#F1F3F6", "#B0BAC9", "#5C6878"

        box = FancyBboxPatch(
            (x_obj - 0.095, y - step_y * 0.34),
            0.15,
            step_y * 0.68,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.9 if not compact else 0.7,
            zorder=5,
        )
        ax.add_patch(box)
        label = _short_obj(oid) + (" ✓" if oid in completed and not compact else "")
        ax.text(
            x_obj - 0.02,
            y,
            label,
            ha="center",
            va="center",
            fontsize=font_node,
            fontweight="bold" if (oid in added_objs or oid in reassgn_objs) else "normal",
            color=tc,
            zorder=6,
        )

    for rid in robots:
        y = rob_y[rid]
        if rid in reassigned:
            fc, ec, tc = "#FDEBD0", "#E67E22", "#8C4A08"
        elif rid in added:
            fc, ec, tc = "#D1F2EB", "#148F77", "#0B5345"
        elif rid in active:
            fc, ec, tc = "#DCEBFF", "#3B7DDD", "#1D4E89"
        else:
            fc, ec, tc = "#FFFFFF", "#C2CBD6", "#6B7785"

        box = FancyBboxPatch(
            (x_rob - 0.075, y - step_y * 0.34),
            0.185,
            step_y * 0.68,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.9 if not compact else 0.7,
            zorder=5,
        )
        ax.add_patch(box)
        ax.text(
            x_rob + 0.017,
            y,
            _short_robot(rid),
            ha="center",
            va="center",
            fontsize=font_node,
            fontweight="bold" if (rid in added or rid in reassigned) else "normal",
            color=tc,
            zorder=6,
        )

    title_fs = 7.8 if compact else 10.5
    ax.set_title(
        f"#{snap['step']:02d}  t = {snap['time_s']:.2f}s  |  active {len(active)} · done {len(completed)}/{len(objects)}\n"
        f"{snap['delta_label']}",
        fontsize=title_fs,
        fontweight="bold",
        color="#1F2937",
        pad=4 if compact else 8,
    )

    if not compact:
        ax.text(x_obj - 0.02, 1.025, "Workpieces", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#374151")
        ax.text(x_rob + 0.017, 1.025, "Robots (C0–C3)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#374151")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.06 if not compact else 1.02)
    ax.axis("off")


def _legend_handles() -> List[Line2D]:
    return [
        Line2D([0], [0], color="#1B9E77", lw=2.4, label="New Assignment"),
        Line2D([0], [0], color="#E67E22", lw=2.4, label="Reassignment"),
        Line2D([0], [0], color="#3B7DDD", lw=1.6, alpha=0.75, label="Ongoing Assignment"),
        Line2D([0], [0], color="#D94848", lw=1.5, ls="--", alpha=0.7, label="Failed / Cancelled"),
    ]


def export_assignment_sequence_plots(
    run_dir: Path | str,
    out_dir: Optional[Path | str] = None,
    change_mode: str = "assign",
    dpi: int = 180,
) -> dict:
    """Export per-change frames + multi-panel overview PNG for a simulation run."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "assignment_sequence"
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    traj_path = run_dir / "joint_trajectories.jsonl"
    events_path = run_dir / "events.jsonl"
    objects, robots, snapshots = load_assignment_timeline(
        traj_path,
        events_path if events_path.exists() else None,
        change_mode=change_mode,
    )

    frame_paths: List[Path] = []
    for snap in snapshots:
        fig, ax = plt.subplots(figsize=(6.2, 7.6), dpi=dpi)
        _draw_snapshot_ax(ax, snap, objects, robots, compact=False)
        fig.legend(
            handles=_legend_handles(),
            loc="lower center",
            ncol=2,
            frameon=False,
            fontsize=8.5,
            bbox_to_anchor=(0.5, 0.01),
        )
        fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.09)
        fpath = frames_dir / f"step_{snap['step']:03d}_t{snap['time_s']:05.2f}s.png"
        fig.savefig(fpath, dpi=dpi, facecolor="white")
        plt.close(fig)
        frame_paths.append(fpath)

    n = len(snapshots)
    cols = min(5, max(1, math.ceil(math.sqrt(n * 1.35))))
    rows = math.ceil(n / cols) if n else 1
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.55, rows * 4.25 + 0.9), dpi=dpi)
    axes_flat = [axes] if (rows * cols == 1) else list(axes.flat)

    for idx, ax in enumerate(axes_flat):
        if idx < n:
            _draw_snapshot_ax(ax, snapshots[idx], objects, robots, compact=True)
        else:
            ax.axis("off")

    fig.suptitle(
        f"Chronological Workpiece–Robot Dynamic Assignment Sequence ({n} changes, mode='{change_mode}')",
        fontsize=14,
        fontweight="bold",
        color="#111827",
        y=0.992,
    )
    fig.legend(
        handles=_legend_handles(),
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.972),
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.935, bottom=0.015, wspace=0.08, hspace=0.18)
    overview_path = out_dir / "assignment_sequence_overview.png"
    fig.savefig(overview_path, dpi=dpi, facecolor="white")
    plt.close(fig)

    return {
        "num_changes": n,
        "change_mode": change_mode,
        "overview_path": str(overview_path),
        "frames_dir": str(frames_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot chronological workpiece-robot assignment connections.")
    parser.add_argument("run_dir", type=Path, help="Directory containing joint_trajectories.jsonl and events.jsonl")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <run_dir>/assignment_sequence)")
    parser.add_argument(
        "--change-mode",
        choices=("assign", "all"),
        default="assign",
        help="'assign': new/reassignment events + final state; 'all': every add/reassign/complete/cancel change",
    )
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    summary = export_assignment_sequence_plots(args.run_dir, args.out_dir, change_mode=args.change_mode, dpi=args.dpi)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
