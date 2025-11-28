import argparse
from pathlib import Path
from collections import defaultdict
import re

import numpy as np
import matplotlib.pyplot as plt
import pickle


def load_aggregated(root: Path, profile: str = None):
    """
    Load aggregated.pkl
    """
    if profile:
        p = root / profile / "aggregated.pkl"
    else:
        p = root / "aggregated.pkl"
    if p.is_file():
        with open(p, "rb") as f:
            return pickle.load(f)
    return None


def load_time(root: Path, profile: str = None):
    """
    Parse Average time per run from experiment_summary.txt
    """
    if profile:
        p = root / profile / "experiment_summary.txt"
    else:
        p = root / "experiment_summary.txt"
    if not p.is_file():
        return None
    text = p.read_text(errors="ignore")
    m = re.search(r"Average time per run:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds", text)
    if not m:
        return None
    return float(m.group(1))


def plot_groups_vs_k(groups, mean_key, pretty_name, out_png, line, inf_threshold=None, y_top_cap=None):
    """
    Plot grouped data (metric vs k for each n) and save to out_png
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    all_ks = set()
    any_inf = False
    data_cache = {}

    threshold_for_inf = inf_threshold if inf_threshold is not None else y_top_cap

    for n_val, data in sorted(groups.items(), key=lambda x: (x[0] is None, x[0])):
        order = np.argsort(data["k"])
        k_arr = np.array(data["k"])[order]
        mean_arr = np.array(data["mean"])[order].astype(float)
        std_arr = np.array(data["std"])[order].astype(float)

        if threshold_for_inf is not None:
            mean_arr = mean_arr.copy()
            mean_arr[mean_arr >= threshold_for_inf] = np.inf

        all_ks.update(k_arr.tolist())
        inf_mask = ~np.isfinite(mean_arr)
        if inf_mask.any():
            any_inf = True

        data_cache[n_val] = {
            "k_arr": k_arr,
            "mean_arr": mean_arr,
            "std_arr": std_arr,
            "inf_mask": inf_mask,
            "label": f"n={n_val}" if n_val is not None else "n=NA",
        }

    if y_top_cap is not None:
        inf_anchor = y_top_cap
    else:
        finite_vals = []
        for d in data_cache.values():
            finite_vals.extend([float(v) for v in d["mean_arr"] if np.isfinite(v)])
        finite_max = max(finite_vals) if finite_vals else 1.0
        inf_anchor = finite_max * 1.1

    linestyle = "-" if line else "None"

    for n_val, d in sorted(data_cache.items(), key=lambda x: (x[0] is None, x[0])):
        mean_plot = d["mean_arr"].copy()
        std_plot = d["std_arr"].copy()
        if d["inf_mask"].any():
            mean_plot[d["inf_mask"]] = inf_anchor
            std_plot[d["inf_mask"]] = 0.0
        ax.errorbar(
            d["k_arr"],
            mean_plot,
            yerr=std_plot,
            marker="o",
            linestyle=linestyle,
            capsize=4,
            label=d["label"],
        )

    ax.set_xlabel("k")
    ax.set_ylabel(mean_key)
    ax.set_title(f"{pretty_name} (mean ± std) vs k")
    ax.set_xticks(sorted(all_ks))
    ax.grid(True, linestyle="--", alpha=0.5)

    if any_inf:
        yticks = sorted(set(list(ax.get_yticks()) + [inf_anchor]))
        ax.set_yticks(yticks)
        ax.set_yticklabels(["∞" if np.isclose(t, inf_anchor) else f"{t:g}" for t in yticks])

    if y_top_cap is not None:
        ax.set_ylim(top=y_top_cap)
    elif any_inf:
        ax.set_ylim(top=inf_anchor * 1.05)

    ax.legend(title="n")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved plot to {out_png}")
    plt.show()


def plot_flat_folders(names, means, stds, mean_key, pretty_name, out_png, line, x_label=None, inf_threshold=None, y_top_cap=None):
    """
    Plot metric for each folder as a separate point
    """
    fig, ax = plt.subplots(figsize=(len(names) * 0.5 + 4, 5))
    x = np.arange(len(names))
    means = np.array(means, dtype=float)
    stds = np.array(stds, dtype=float)

    threshold_for_inf = inf_threshold if inf_threshold is not None else y_top_cap

    if threshold_for_inf is not None:
        inf_mask = means >= threshold_for_inf
        means = means.copy()
        means[inf_mask] = np.inf

    if y_top_cap is not None:
        inf_anchor = y_top_cap
    else:
        finite_vals = [float(v) for v in means if np.isfinite(v)]
        finite_max = max(finite_vals) if finite_vals else 1.0
        inf_anchor = finite_max * 1.1
    any_inf = np.isinf(means).any()

    plot_means = means.copy()
    plot_stds = stds.copy()
    if any_inf:
        inf_entries = ~np.isfinite(plot_means)
        plot_means[inf_entries] = inf_anchor
        plot_stds[inf_entries] = 0.0

    linestyle = "-" if line else "None"

    ax.errorbar(x, plot_means, yerr=plot_stds, marker="o", linestyle=linestyle, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_xlabel(x_label or "folder")
    ax.set_ylabel(mean_key)
    ax.set_title(f"{pretty_name} (mean ± std)")
    ax.grid(True, linestyle="--", alpha=0.5)

    if any_inf:
        yticks = sorted(set(list(ax.get_yticks()) + [inf_anchor]))
        ax.set_yticks(yticks)
        ax.set_yticklabels(["∞" if np.isclose(t, inf_anchor) else f"{t:g}" for t in yticks])

    if y_top_cap is not None:
        ax.set_ylim(top=y_top_cap)
    elif any_inf:
        ax.set_ylim(top=inf_anchor * 1.05)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved plot to {out_png}")
    plt.show()


def handle_metric_option(option, root, subdirs, args):
    mean_key_map = {
        "hr": ("hitting_ratio_mean", "hitting_ratio_std", "Hitting ratio"),
        "hr50": ("hitting_ratio_50_mean", "hitting_ratio_50_std", "Hitting ratio @50"),
        "hr80": ("hitting_ratio_80_mean", "hitting_ratio_80_std", "Hitting ratio @80"),
        "auc": ("auc_mean", "auc_std", "AUC"),
        "gap": ("best_gap_mean", "best_gap_std", "Best GAP"),
        "bpt": ("best_policy_timestep_mean", "best_policy_timestep_std", "Best Policy Timestep"),
    }
    if option not in mean_key_map:
        print(f"Unknown metric option {option}, skipping.")
        return
    mean_key, std_key, pretty_name = mean_key_map[option]

    if args.folder:
        groups = defaultdict(lambda: {"k": [], "mean": [], "std": []})
        for k_dir in subdirs:
            agg = load_aggregated(k_dir, args.folder)
            if not agg:
                continue
            k_val = agg.get("k")
            mean = agg.get(mean_key)
            std = agg.get(std_key, 0.0)
            n = agg.get("n")
            if k_val is None or mean is None:
                continue
            groups[n]["k"].append(k_val)
            groups[n]["mean"].append(mean)
            groups[n]["std"].append(std)
        if not groups:
            print(f"No `{args.folder}/aggregated.pkl` found under any subfolder of {root} for option {option}")
            return
        out_file = root / f"{option}_{args.folder}.png"
        plot_groups_vs_k(groups, mean_key, pretty_name, out_file, args.line, args.inf_threshold, args.y_top_cap)
    else:
        if args.by_n:
            groups = defaultdict(lambda: {"k": [], "mean": [], "std": []})
            for d in subdirs:
                agg = load_aggregated(d)
                if not agg:
                    continue
                k_val = agg.get("k")
                mean = agg.get(mean_key)
                std = agg.get(std_key, 0.0)
                n = agg.get("n")
                if k_val is None or mean is None:
                    continue
                groups[n]["k"].append(k_val)
                groups[n]["mean"].append(mean)
                groups[n]["std"].append(std)
            if not groups:
                print(f"No aggregated.pkl with required keys found under any subfolder of {root} for option {option}")
                return
            out_file = root / f"{option}_by_n.png"
            plot_groups_vs_k(groups, mean_key, pretty_name, out_file, args.line, args.inf_threshold, args.y_top_cap)
        else:
            names, means, stds = [], [], []
            for d in subdirs:
                agg = load_aggregated(d)
                if not agg:
                    continue
                mean = agg.get(mean_key)
                std = agg.get(std_key, 0.0)
                if mean is None:
                    continue
                names.append(d.name)
                means.append(mean)
                stds.append(std)
            if not names:
                print(f"No aggregated.pkl found directly under any subfolder of {root} for option {option}")
                return
            out_file = root / f"{option}_per_folder.png"
            plot_flat_folders(names, means, stds, mean_key, pretty_name, out_file, args.line, args.x_label, args.inf_threshold, args.y_top_cap)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot metric vs k (with -f or -n) or metric per folder (no -f/-n). "
            "Use -t to plot average time per run from experiment_summary.txt."
        )
    )
    parser.add_argument(
        "-r", "--root", default=".",
        help="root directory containing subfolders",
    )
    parser.add_argument(
        "-f", "--folder",
        help="profile subfolder name inside each folder. If omitted, behavior depends on -n.",
    )
    parser.add_argument(
        "-n", "--by-n", action="store_true",
        help="when no -f is provided, group by n and plot metric vs k using aggregated.pkl in each subfolder",
    )
    parser.add_argument(
        "-o", "--option", default="hr",
        choices=["hr", "hr50", "hr80", "auc", "gap", "bpt", "all"],
        help="metric to plot (or 'all' to plot every metric except time)",
    )
    parser.add_argument(
        "-l", "--line", action="store_true",
        help="include lines connecting the points in the plot",
    )
    parser.add_argument(
        "-t", "--time", action="store_true",
        help="plot average time per run from experiment_summary.txt instead of the usual metrics",
    )
    parser.add_argument(
        "-x", "--x-label", default=None,
        help="custom x-axis label for per-folder plots (default: 'folder')",
    )
    parser.add_argument(
        "-i", "--inf", dest="inf_threshold", type=float, default=None,
        help="treat any value >= this threshold as +∞ in the plot (e.g., -i 1000)"
    )
    parser.add_argument(
        "-m", "--max", dest="y_top_cap", type=float, default=None,
        help="cap y-axis at this value; values >= (this cap unless -i is set) are drawn at the top as ∞"
    )

    args = parser.parse_args()

    if args.folder and args.by_n:
        parser.error("Option -n/--by-n cannot be used with -f; grouping by n already happens when -f is provided.")
    if args.option == "all" and args.time:
        parser.error("Option -o all cannot be used with -t; use -t alone for time plots or remove 'all'.")

    root = Path(args.root)
    if not root.is_dir():
        parser.error(f"Specified root `{root}` is not a directory")

    subdirs = [d for d in sorted(root.iterdir()) if d.is_dir()]

    if args.time:
        mean_key = "time_per_run"
        pretty_name = "Average time per run (seconds)"

        if args.by_n:
            groups = defaultdict(lambda: {"k": [], "mean": [], "std": []})
            for k_dir in subdirs:
                agg = load_aggregated(k_dir, args.folder) if args.folder else load_aggregated(k_dir)
                if not agg:
                    continue
                k_val = agg.get("k")
                n = agg.get("n")
                if k_val is None:
                    continue
                t = load_time(k_dir, args.folder) if args.folder else load_time(k_dir)
                if t is None:
                    continue
                groups[n]["k"].append(k_val)
                groups[n]["mean"].append(t)
                groups[n]["std"].append(0.0)
            if not groups:
                print(f"No suitable aggregated.pkl/experiment_summary.txt combination found under any subfolder of {root}")
                return
            out_file = root / (f"time_per_run_{args.folder}_by_n.png" if args.folder else "time_per_run_by_n.png")
            plot_groups_vs_k(groups, mean_key, pretty_name, out_file, args.line, args.inf_threshold, args.y_top_cap)
            return

        names, means, stds = [], [], []
        for d in subdirs:
            t = load_time(d, args.folder) if args.folder else load_time(d)
            if t is None:
                continue
            names.append(d.name)
            means.append(t)
            stds.append(0.0)
        if not names:
            if not args.folder:
                t_root = load_time(root)
                if t_root is not None:
                    names = [root.name or str(root)]
                    means = [t_root]
                    stds = [0.0]
            if not names:
                parser.error("No experiment_summary.txt with 'Average time per run' found under expected locations.")
        out_file = root / (f"time_per_run_{args.folder}.png" if args.folder else ("time_per_run.png" if len(names) == 1 else "time_per_run_per_folder.png"))
        plot_flat_folders(names, means, stds, mean_key, pretty_name, out_file, args.line, args.x_label, args.inf_threshold, args.y_top_cap)
        return

    if args.option == "all":
        for opt in ["hr", "hr50", "hr80", "auc", "gap", "bpt"]:
            handle_metric_option(opt, root, subdirs, args)
    else:
        handle_metric_option(args.option, root, subdirs, args)


if __name__ == "__main__":
    main()
