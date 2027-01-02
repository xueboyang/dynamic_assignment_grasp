#!/usr/bin/env python3
"""Per-robot joint kinematics curve exporter (position, velocity, acceleration, jerk, snap).

Generates for every robot recorded in `joint_trajectories.jsonl`:
1. `<out_dir>/<robot_id>_kinematics.png` — 5-row shared-time-axis figure showing
   Position (rad), Velocity (rad/s), Acceleration (rad/s^2), Jerk (rad/s^3),
   and Snap (rad/s^4) across all joints.
2. `<out_dir>/<robot_id>_kinematics.csv` — full time-series table for downstream
   analysis or paper plotting.
3. `<out_dir>/kinematics_summary.json` — per-robot peak (max |x|) and RMS metrics.

Works standalone on any run directory containing `joint_trajectories.jsonl`, or
can be called directly from `run_isaac_assignment.py`:

    from assignment_pipeline.joint_kinematics_plots import export_joint_kinematics_plots
    export_joint_kinematics_plots(run_dir)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_JOINT_COLORS = [
    "#1F77B4",  # J1 blue
    "#FF7F0E",  # J2 orange
    "#2CA02C",  # J3 green
    "#D62728",  # J4 red
    "#9467BD",  # J5 purple
    "#8C564B",  # J6 brown
]


def _natural_key(text: str) -> Tuple:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", text))


def _segmented_gradient(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Compute time derivative d(values)/dt without spiking across time gaps."""
    n = len(times)
    out = np.zeros_like(values, dtype=float)
    if n < 2:
        return out
    dt = np.diff(times)
    pos_dt = dt[dt > 1e-9]
    if len(pos_dt) == 0:
        return out
    med_dt = float(np.median(pos_dt))
    gap_indices = np.where(dt > max(2.5 * med_dt, 0.25))[0] + 1
    splits = np.concatenate(([0], gap_indices, [n]))
    for start, end in zip(splits[:-1], splits[1:]):
        seg_len = end - start
        if seg_len < 2:
            continue
        t_seg = times[start:end]
        v_seg = values[start:end]
        order = 2 if seg_len >= 3 else 1
        out[start:end] = np.gradient(v_seg, t_seg, axis=0, edge_order=order)
    return out


def _load_robot_series(trajectories_path: Path) -> Dict[str, dict]:
    """Load and chronologically deduplicate per-robot joint trajectories."""
    grouped: Dict[str, List[dict]] = defaultdict(list)
    with trajectories_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = row.get("robot_id")
            if not rid or "q_rad" not in row:
                continue
            grouped[rid].append(row)

    series: Dict[str, dict] = {}
    for rid in sorted(grouped.keys(), key=_natural_key):
        rows = sorted(grouped[rid], key=lambda r: float(r["time_s"]))
        # Deduplicate strictly identical timestamps while keeping the latest record
        dedup: List[dict] = []
        for r in rows:
            t_cur = float(r["time_s"])
            if dedup and abs(t_cur - float(dedup[-1]["time_s"])) <= 1e-9:
                dedup[-1] = r
            else:
                dedup.append(r)

        times = np.array([float(r["time_s"]) for r in dedup], dtype=float)
        q = np.array([r["q_rad"] for r in dedup], dtype=float)
        dof = q.shape[1]

        has_dq = all(isinstance(r.get("dq_rad_s"), list) and len(r["dq_rad_s"]) == dof for r in dedup)
        dq = np.array([r["dq_rad_s"] for r in dedup], dtype=float) if has_dq else _segmented_gradient(q, times)

        has_ddq = all(
            isinstance(r.get("ddq_rad_s2"), list)
            and len(r["ddq_rad_s2"]) == dof
            and all(np.isfinite(r["ddq_rad_s2"]))
            for r in dedup
        )
        ddq = np.array([r["ddq_rad_s2"] for r in dedup], dtype=float) if has_ddq else _segmented_gradient(dq, times)

        jerk = _segmented_gradient(ddq, times)
        snap = _segmented_gradient(jerk, times)

        series[rid] = {
            "time_s": times,
            "phase": [str(r.get("phase") or "") for r in dedup],
            "status": [str(r.get("status") or "") for r in dedup],
            "q": q,
            "dq": dq,
            "ddq": ddq,
            "jerk": jerk,
            "snap": snap,
        }
    return series


def _write_robot_csv(csv_path: Path, data: dict) -> None:
    dof = data["q"].shape[1]
    headers = ["time_s", "phase", "status"]
    for prefix in ("q", "dq", "ddq", "jerk", "snap"):
        headers.extend([f"{prefix}{j + 1}" for j in range(dof)])
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(len(data["time_s"])):
            row = [f"{data['time_s'][i]:.6f}", data["phase"][i], data["status"][i]]
            for key in ("q", "dq", "ddq", "jerk", "snap"):
                row.extend(f"{val:.6f}" for val in data[key][i])
            writer.writerow(row)


def _plot_robot_curves(png_path: Path, robot_id: str, data: dict, dpi: int = 180) -> None:
    t = data["time_s"]
    dof = data["q"].shape[1]
    panels = [
        ("q", "Position (rad)"),
        ("dq", "Velocity (rad/s)"),
        ("ddq", "Acceleration (rad/s²)"),
        ("jerk", "Jerk (rad/s³)"),
        ("snap", "Snap (rad/s⁴)"),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(11.5, 12.0), sharex=True, dpi=dpi)
    for ax, (key, ylabel) in zip(axes, panels):
        arr = data[key]
        for j in range(dof):
            color = _JOINT_COLORS[j % len(_JOINT_COLORS)]
            ax.plot(t, arr[:, j], lw=1.25, color=color, label=f"J{j + 1}")
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
        ax.set_title(f"{ylabel}   (max |·| = {peak:.2f})", loc="right", fontsize=8.5, color="#4B5563", pad=2)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Simulation Time (s)", fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"Joint Kinematics Curves — {robot_id} ({len(t)} samples, t = {t[0]:.2f}–{t[-1]:.2f} s)",
        fontsize=12.5,
        fontweight="bold",
        color="#111827",
        y=0.988,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=dof,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.962),
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.925, bottom=0.055, hspace=0.28)
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def export_joint_kinematics_plots(
    run_dir: Path | str,
    out_dir: Optional[Path | str] = None,
    dpi: int = 180,
) -> dict:
    """Export per-robot position/velocity/acceleration/jerk/snap plots and CSVs."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "joint_kinematics"
    out_dir.mkdir(parents=True, exist_ok=True)

    traj_path = run_dir / "joint_trajectories.jsonl"
    series = _load_robot_series(traj_path)

    robots_summary: Dict[str, dict] = {}
    for rid, data in series.items():
        safe_rid = re.sub(r"[^A-Za-z0-9_.-]+", "_", rid)
        png_path = out_dir / f"{safe_rid}_kinematics.png"
        csv_path = out_dir / f"{safe_rid}_kinematics.csv"
        _plot_robot_curves(png_path, rid, data, dpi=dpi)
        _write_robot_csv(csv_path, data)
        metrics = {}
        for key in ("q", "dq", "ddq", "jerk", "snap"):
            arr = data[key]
            metrics[f"{key}_max_abs"] = [round(float(v), 4) for v in np.max(np.abs(arr), axis=0)]
            metrics[f"{key}_rms"] = [round(float(v), 4) for v in np.sqrt(np.mean(arr ** 2, axis=0))]
        robots_summary[rid] = {
            "samples": int(len(data["time_s"])),
            "png_path": str(png_path),
            "csv_path": str(csv_path),
            **metrics,
        }

    summary = {
        "out_dir": str(out_dir),
        "robot_count": len(robots_summary),
        "robots": robots_summary,
    }
    summary_path = out_dir / "kinematics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot per-robot joint position, velocity, acceleration, jerk, and snap curves."
    )
    parser.add_argument("run_dir", type=Path, help="Directory containing joint_trajectories.jsonl")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <run_dir>/joint_kinematics)")
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    summary = export_joint_kinematics_plots(args.run_dir, args.out_dir, dpi=args.dpi)
    print(json.dumps({"out_dir": summary["out_dir"], "robot_count": summary["robot_count"], "summary_path": summary["summary_path"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
