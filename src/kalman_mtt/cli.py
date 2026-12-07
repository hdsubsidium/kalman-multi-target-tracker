"""Command-line demo: simulate a scenario, track it, report metrics, save a plot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np

from .runner import RunResult, run_scenario
from .simulation import SCENARIOS, ScenarioConfig, scenario_from_name


def _plot(run: RunResult, output: Path, title: str) -> None:
    sim = run.simulation
    history = run.history
    metrics = run.metrics

    fig, (ax, ax_metrics) = plt.subplots(
        1,
        2,
        figsize=(15.0, 6.6),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    clutter = [scan.measurements[scan.sources < 0] for scan in sim.scans]
    clutter = np.vstack([c for c in clutter if len(c)]) if any(len(c) for c in clutter) else np.zeros((0, 2))
    if len(clutter):
        ax.scatter(
            clutter[:, 0],
            clutter[:, 1],
            s=8,
            c="0.72",
            marker=".",
            linewidths=0,
            label="clutter",
            zorder=1,
        )

    det_chunks = [scan.measurements[scan.sources >= 0] for scan in sim.scans]
    detections = (
        np.vstack([d for d in det_chunks if len(d)])
        if any(len(d) for d in det_chunks)
        else np.zeros((0, 2))
    )
    if len(detections):
        ax.scatter(
            detections[:, 0],
            detections[:, 1],
            s=10,
            facecolors="none",
            edgecolors="tab:blue",
            linewidths=0.5,
            alpha=0.45,
            label="detections",
            zorder=2,
        )

    for target_idx in range(sim.n_targets):
        path = sim.truth[:, target_idx]
        ax.plot(
            path[:, 0],
            path[:, 1],
            linestyle=(0, (7, 5)),
            color="black",
            linewidth=1.6,
            alpha=0.8,
            label="truth" if target_idx == 0 else None,
            zorder=9,
        )
        ax.plot(path[0, 0], path[0, 1], marker="o", color="black", markersize=4, zorder=8)

    track_paths: dict[int, list[np.ndarray]] = {}
    for result in history:
        for snapshot in result.confirmed:
            track_paths.setdefault(snapshot.track_id, []).append(snapshot.position)

    colors = plt.get_cmap("tab10")
    for color_idx, (track_id, points) in enumerate(sorted(track_paths.items())):
        path = np.vstack(points)
        ax.plot(
            path[:, 0],
            path[:, 1],
            color=colors(color_idx % 10),
            linewidth=1.3,
            alpha=0.9,
            label="estimated tracks" if color_idx == 0 else None,
            zorder=5,
        )
        ax.plot(
            path[0, 0],
            path[0, 1],
            marker="x",
            color=colors(color_idx % 10),
            markersize=6,
            zorder=6,
        )

    ax.set_xlim(sim.region[0], sim.region[1])
    ax.set_ylim(sim.region[2], sim.region[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Truth, measurements and confirmed tracks")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.9)

    times = np.array([r.time for r in history])
    rmse = np.array(metrics.per_step_rmse, dtype=float)
    counts = np.array(metrics.per_step_tracks, dtype=float)

    ax_metrics.plot(times, rmse, color="tab:red", linewidth=1.6, label="per-frame position RMSE")
    ax_metrics.set_xlabel("time [s]")
    ax_metrics.set_ylabel("position RMSE [m]", color="tab:red")
    ax_metrics.tick_params(axis="y", labelcolor="tab:red")
    ax_metrics.set_ylim(bottom=0)
    ax_metrics.grid(alpha=0.25)

    count_axis = ax_metrics.twinx()
    count_axis.step(times, counts, where="mid", color="tab:green", linewidth=1.4, label="confirmed tracks")
    count_axis.axhline(
        sim.n_targets,
        color="tab:green",
        linestyle=":",
        linewidth=1.2,
        label="true targets",
    )
    count_axis.set_ylabel("track count", color="tab:green")
    count_axis.tick_params(axis="y", labelcolor="tab:green")
    max_count = max(
        4.5,
        float(sim.n_targets) * 1.25,
        float(counts.max()) * 1.25 if len(counts) else 0.0,
    )
    count_axis.set_ylim(0, max_count)

    lines = ax_metrics.get_lines() + count_axis.get_lines()
    ax_metrics.legend(lines, [line.get_label() for line in lines], loc="upper right", fontsize=8)
    ax_metrics.set_title("Estimation error and cardinality")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _print_report(run: RunResult, config: ScenarioConfig, output: Path) -> None:
    sim = run.simulation
    print("Kalman multi-target tracker - demo")
    print("-" * 44)
    print(f"Scenario             {config.scenario_name}")
    print(f"Targets / frames     {sim.n_targets} / {len(sim.scans)}")
    print(f"Duration / dt        {config.duration:.1f} s / {config.dt:.1f} s")
    print(f"Measurement sigma    {config.meas_sigma:.1f} m")
    print(f"P_detect / clutter   {config.p_detect:.2f} / {config.clutter_rate:.0f} per scan")
    print(f"Seed                 {config.seed}")
    print("-" * 44)
    print(run.metrics.summary())
    print("-" * 44)
    print(f"Plot                 {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalman-mtt",
        description="2D multi-target tracking demo with Kalman filters and GNN association.",
    )
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="crossing")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--duration", type=float, default=60.0, help="seconds")
    parser.add_argument("--dt", type=float, default=1.0, help="sampling interval in seconds")
    parser.add_argument("--meas-sigma", type=float, default=10.0, help="position noise std in metres")
    parser.add_argument("--pd", type=float, default=0.85, help="probability of detection")
    parser.add_argument("--clutter", type=float, default=20.0, help="mean false alarms per scan")
    parser.add_argument("--process-var", type=float, default=0.1, help="CV process noise q in m^2/s^3")
    parser.add_argument("--confirm-hits", type=int, default=4, help="M in the M-of-N confirmation rule")
    parser.add_argument("--confirm-window", type=int, default=6, help="N in the M-of-N confirmation rule")
    parser.add_argument("--max-misses", type=int, default=4, help="consecutive misses before deletion")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/demo_tracks.png"),
        help="PNG path for the summary figure",
    )
    parser.add_argument("--json", type=Path, default=None, help="optional path for metrics JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = ScenarioConfig(
            targets=scenario_from_name(args.scenario),
            duration=args.duration,
            dt=args.dt,
            meas_sigma=args.meas_sigma,
            p_detect=args.pd,
            clutter_rate=args.clutter,
            seed=args.seed,
            scenario_name=args.scenario,
        )
        run = run_scenario(
            config,
            process_var=args.process_var,
            confirm_hits=args.confirm_hits,
            confirm_window=args.confirm_window,
            max_misses=args.max_misses,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    title = (
        f"{args.scenario}: {run.simulation.n_targets} targets, "
        f"sigma={args.meas_sigma:.0f} m, P_d={args.pd:.2f}, "
        f"clutter={args.clutter:.0f}/scan, seed={args.seed}"
    )
    _plot(run, args.output, title)
    _print_report(run, config, args.output)

    if args.json:
        payload = {
            "scenario": args.scenario,
            "seed": args.seed,
            "n_targets": run.simulation.n_targets,
            "n_frames": len(run.simulation.scans),
            "metrics": run.metrics.as_dict(include_series=True),
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Metrics JSON         {args.json}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
