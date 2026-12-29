"""Render results for both simulators, including recordings without ground truth."""

import csv
import json

import numpy as np

from .r1_model import PARAMETERS


def export(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((path / "summary.json").read_text())
    manifest = json.loads((path / "manifest.json").read_text())
    task = manifest.get("task", "single")
    label = "12-joint simultaneous identification" if task == "legs" else "single-joint identification"
    kind = "hardware log" if manifest.get("data_kind") == "hardware" else "synthetic log"
    engine = manifest.get("backend", "mujoco")
    label += f" | {engine}, {kind}"
    if manifest.get("exploratory_only"):
        label += " | EXPLORATORY"
    nrow = (len(rows) + 2) // 3
    ncol = min(3, len(rows))
    overview, axes = plt.subplots(
        nrow, ncol, figsize=(16 if ncol > 1 else 10, 3.2 * nrow + 1.6), squeeze=False
    )
    params = []
    for k, row in enumerate(rows):
        folder = path / row["joint"]
        data_dir = path / manifest.get("data_dir", row["joint"])
        with np.load(data_dir / "collection.npz", allow_pickle=False) as z:
            j = list(z["joint_names"]).index(row["joint"])
            t = z["time"]
            q = z["dof_pos"][:, j]
            desired = z["applied_dof_pos" if "applied_dof_pos" in z else "des_dof_pos"][:, j]
        with np.load(data_dir / "comparison.npz", allow_pickle=False) as z:
            vt = z["validation_time"]
            before, after = [z[key][:, j] for key in ["before", "after"]]
            vq, vb, va = [
                z[key][:, j]
                for key in ["validation_reference", "validation_before", "validation_after"]
            ]
        fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex="col")
        for ax, x, ref, old, new, title in [
            (axs[0, 0], t, q, before, after, "Identification trajectory (used for fitting)"),
            (axs[0, 1], vt, vq, vb, va, "Held-out validation trajectory (not used for fitting)"),
        ]:
            ax.plot(x, ref, color="black", lw=1.6, label="Encoder reference")
            ax.plot(x, old, color="#be6471", lw=1, label="Before identification (initial parameters)")
            ax.plot(
                x, new, "--", color="#168f80", lw=1.5, label="After identification (fitted parameters)"
            )
            ax.set_title(title)
            ax.legend(fontsize=8)
            ax.set_ylabel("Joint position [rad]")
            ax.grid(alpha=0.25)
        axs[1, 0].plot(t, before - q, color="#be6471", label="Before minus reference")
        axs[1, 0].plot(t, after - q, color="#168f80", label="After minus reference")
        axs[1, 1].plot(vt, vb - vq, color="#be6471", label="Before minus reference")
        axs[1, 1].plot(vt, va - vq, color="#168f80", label="After minus reference")
        for ax in axs[1]:
            ax.axhline(0, color="gray", lw=0.6)
            ax.legend(fontsize=8)
            ax.set_title("Response error (closer to zero is better)")
        for ax in axs[1]:
            ax.set(xlabel="Time [s]", ylabel="Position error [rad]")
            ax.grid(alpha=0.25)
        fig.suptitle(
            "XCBOT V14 " + row["joint"] + f" | {label}",
            fontsize=13,
        )
        fig.tight_layout()
        fig.savefig(folder / "before_after.png", dpi=155)
        plt.close(fig)
        ax = axes.flat[k]
        ax.plot(t, desired, color="#5478a5", alpha=0.8, lw=1.1, label="Command")
        ax.plot(t, q, color="black", lw=1.4, label="Encoder reference")
        ax.plot(t, before, color="#be6471", lw=0.8, label="Before identification")
        ax.plot(t, after, "--", color="#168f80", lw=1.2, label="After identification")
        ax.set_title(row["joint"], fontsize=10)
        ax.set(xlabel="Time [s]", ylabel="Joint position [rad]")
        ax.grid(alpha=0.25)
        for name in manifest.get("parameters", PARAMETERS):
            if name == "delay" and task == "legs":
                continue
            params.append(
                dict(
                    joint=row["joint"],
                    parameter=name,
                    reference_value=row.get("synthetic_truth", {}).get(name),
                    identified_value=row["parameters"][name],
                    absolute_error=(
                        abs(row["parameters"][name] - row["synthetic_truth"][name])
                        if name in row.get("synthetic_truth", {})
                        else None
                    ),
                )
            )
    if task == "legs":
        truth_delay = rows[0].get("synthetic_truth", {}).get("delay")
        delay = rows[0]["parameters"]["delay"]
        params.append(
            dict(
                joint="shared",
                parameter="delay",
                reference_value=truth_delay,
                identified_value=delay,
                absolute_error=abs(delay - truth_delay) if truth_delay is not None else None,
            )
        )
    for ax in list(axes.flat)[len(rows) :]:
        ax.set_visible(False)
    overview.suptitle(f"XCBOT V14 / {label}", fontsize=14)
    overview.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.5 / overview.get_figheight()),
        ncol=4,
        fontsize=9,
    )
    overview.tight_layout(rect=(0, 0, 1, 1 - 0.9 / overview.get_figheight()))
    overview.savefig(path / "ALL_JOINTS_BEFORE_AFTER.png", dpi=155)
    overview.savefig(path / "ALL_JOINTS_BEFORE_AFTER.pdf")
    plt.close(overview)
    for folder in (
        [path / manifest["data_dir"]]
        if "data_dir" in manifest
        else [path / row["joint"] for row in rows]
    ):
        history = json.loads((folder / "history.json").read_text())
        fig, ax = plt.subplots(figsize=(7, 4))
        scores = [max(h["best_rmse_rad"], 1e-14) for h in history]
        ax.semilogy([h["generation"] for h in history], scores, label="CMA-ES best so far")
        trace = manifest.get("refinement_rmse_rad")
        if manifest.get("cma_rmse_rad") is not None:
            scores[-1] = manifest["cma_rmse_rad"]
            ax.scatter(len(history), scores[-1], label="Selected estimate", color="#168f80")
            ax.legend()
        if trace:
            ax.semilogy(
                np.arange(len(history), len(history) + len(trace) + 1),
                [scores[-1], *trace],
                "o-",
                ms=3,
                label="Gauss-Newton",
            )
            ax.legend()
        ax.set(
            xlabel="Iteration",
            ylabel="Training RMSE [rad]",
            title=("12 lower-body joints" if task == "legs" else folder.name)
            + " | Training convergence",
        )
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(folder / "convergence.png", dpi=155)
        plt.close(fig)
    if manifest.get("parameter_order") and isinstance(manifest["parameter_order"], list):
        by_name = {
            ("delay" if p["parameter"] == "delay" else p["parameter"] + "/" + p["joint"]): p
            for p in params
        }
        params = [by_name[key] for key in manifest["parameter_order"]]
    with (path / "parameters.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(params[0]))
        w.writeheader()
        w.writerows(params)
    keys = [
        "joint",
        "rmse_rad",
        "baseline_rmse_rad",
        "validation_rmse_rad",
        "baseline_validation_rmse_rad",
    ]
    with (path / "errors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r[k] for k in keys} for r in rows])
    print("[R1 REPORT]", path.resolve(), flush=True)
