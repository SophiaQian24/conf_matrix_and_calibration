import sys
sys.path.insert(0, './')

import os
import csv
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from data_utils import load_CIFAR10H, simulate_single_human
from combination_methods import OracleCombiner
from calibrators import TSCalibrator
from metrics import get_ECE, get_cw_ECE, get_NLL, get_acc

def plot_model_vs_comb_metric(
    avg,
    x_metric,
    y_metric,
    model_name,
    human_train_size,
    seed,
    output_dir,
    title_suffix="",
):
    """
    Plot combined metric as a function of standalone model metric.
    Each point is one fixed temperature T.
    """

    plt.figure(figsize=(7, 6))

    # Sort by T so the line follows the temperature sweep order.
    plot_df = avg.sort_values("T")

    plt.plot(
        plot_df[x_metric],
        plot_df[y_metric],
        marker="o",
        linestyle="-",
        label="Fixed T sweep",
    )

    # Annotate each point with T.
    for _, row in plot_df.iterrows():
        plt.annotate(
            f"T={row['T']}",
            (row[x_metric], row[y_metric]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )

    # Reference line y = x.
    min_val = min(plot_df[x_metric].min(), plot_df[y_metric].min())
    max_val = max(plot_df[x_metric].max(), plot_df[y_metric].max())
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--",
        linewidth=1,
        label="y = x",
    )

    plt.xlabel(x_metric)
    plt.ylabel(y_metric)

    if title_suffix:
        plt.title(f"{model_name}: {title_suffix}")
    else:
        plt.title(f"{model_name}: {y_metric} vs {x_metric}")

    plt.legend()
    plt.tight_layout()

    out_fig = os.path.join(
        output_dir,
        f"{model_name}_{y_metric}_vs_{x_metric}_h{human_train_size}_seed{seed}.png"
    )
    plt.savefig(out_fig, dpi=200)
    print(f"Saved plot to {out_fig}")
    plt.close()

def plot_metric_vs_metric_no_diag(
    avg,
    x_metric,
    y_metric,
    model_name,
    human_train_size,
    seed,
    output_dir,
    title_suffix="",
):
    """
    Plot y_metric as a function of x_metric.
    Use this when x and y are different types of metrics,
    e.g. model_ECE_mass vs comb_acc, so y=x is not meaningful.
    Each point is one fixed temperature T.
    """

    plt.figure(figsize=(7, 6))

    plot_df = avg.sort_values("T")

    plt.plot(
        plot_df[x_metric],
        plot_df[y_metric],
        marker="o",
        linestyle="-",
        label="Fixed T sweep",
    )

    for _, row in plot_df.iterrows():
        plt.annotate(
            f"T={row['T']}",
            (row[x_metric], row[y_metric]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )

    plt.xlabel(x_metric)
    plt.ylabel(y_metric)

    if title_suffix:
        plt.title(f"{model_name}: {title_suffix}")
    else:
        plt.title(f"{model_name}: {y_metric} vs {x_metric}")

    plt.legend()
    plt.tight_layout()

    out_fig = os.path.join(
        output_dir,
        f"{model_name}_{y_metric}_vs_{x_metric}_h{human_train_size}_seed{seed}.png"
    )
    plt.savefig(out_fig, dpi=200)
    print(f"Saved plot to {out_fig}")
    plt.close()

def run_one_model(
    model_name,
    seed=0,
    n_runs=5,
    test_size=0.3,
    human_train_size=-1,
    output_dir="output/manual_temperature_sweep",
):
    os.makedirs(output_dir, exist_ok=True)

    human_counts, model_probs, y_true = load_CIFAR10H(model_name)
    y_h = simulate_single_human(human_counts, seed=seed)

    temperatures = [
        0.25, 0.35, 0.5, 0.75,
        1.0, 1.25, 1.5, 2.0,
        3.0, 5.0, 8.0, 10.0
    ]

    rows = []

    for run_id in tqdm(range(n_runs), desc=f"{model_name} runs"):
        split_seed = seed + run_id

        y_h_tr, y_h_te, model_probs_tr, model_probs_te, y_true_tr, y_true_te = train_test_split(
            y_h,
            model_probs,
            y_true,
            test_size=test_size,
            random_state=split_seed,
            stratify=y_true,
        )

        # Optionally use fewer labeled human examples to estimate the confusion matrix.
        if human_train_size > 0 and human_train_size < len(y_true_tr):
            rng = np.random.default_rng(split_seed)
            sub_idx = rng.choice(len(y_true_tr), size=human_train_size, replace=False)

            y_h_conf = y_h_tr[sub_idx]
            model_probs_conf = model_probs_tr[sub_idx]
            y_true_conf = y_true_tr[sub_idx]
        else:
            y_h_conf = y_h_tr
            model_probs_conf = model_probs_tr
            y_true_conf = y_true_tr

        # Use the codebase's OracleCombiner to estimate the human confusion matrix.
        # calibration_method='none' prevents automatic temperature fitting.
        combiner = OracleCombiner(calibration_method='none')
        combiner.fit(model_probs_conf, y_h_conf, y_true_conf)

        for T in temperatures:
            # Manually set fixed temperature using the codebase's TSCalibrator.
            # Do NOT call fit on this calibrator; we want fixed T, not learned T.
            combiner.calibrator = TSCalibrator(temperature=T)

            # Model-alone calibrated probabilities under this fixed T.
            model_probs_calibrated_te = combiner.calibrate(model_probs_te)

            # P+L combined probabilities under this fixed T and learned confusion matrix.
            y_comb_prob_te = combiner.combine_proba(model_probs_te, y_h_te)

            y_model_pred_te = np.argmax(model_probs_calibrated_te, axis=1)
            y_comb_pred_te = np.argmax(y_comb_prob_te, axis=1)

            row = {
                "model_name": model_name,
                "run_id": run_id,
                "seed": split_seed,
                "human_train_size": len(y_true_conf),
                "T": T,

                "human_acc": get_acc(y_h_te, y_true_te),

                "model_acc": get_acc(y_model_pred_te, y_true_te),
                "model_ECE_width": get_ECE(model_probs_calibrated_te, y_true_te, mode="width"),
                "model_ECE_mass": get_ECE(model_probs_calibrated_te, y_true_te, mode="mass"),
                "model_cwECE_width": get_cw_ECE(model_probs_calibrated_te, y_true_te, mode="width"),
                "model_cwECE_mass": get_cw_ECE(model_probs_calibrated_te, y_true_te, mode="mass"),
                "model_NLL": get_NLL(model_probs_calibrated_te, y_true_te),

                "comb_acc": get_acc(y_comb_pred_te, y_true_te),
                "comb_ECE_width": get_ECE(y_comb_prob_te, y_true_te, mode="width"),
                "comb_ECE_mass": get_ECE(y_comb_prob_te, y_true_te, mode="mass"),
                "comb_cwECE_width": get_cw_ECE(y_comb_prob_te, y_true_te, mode="width"),
                "comb_cwECE_mass": get_cw_ECE(y_comb_prob_te, y_true_te, mode="mass"),
                "comb_NLL": get_NLL(y_comb_prob_te, y_true_te),
            }

            rows.append(row)

    df = pd.DataFrame(rows)

    out_csv = os.path.join(
        output_dir,
        f"{model_name}_fixed_T_h{human_train_size}_seed{seed}.csv"
    )
    df.to_csv(out_csv, index=False)
    print(f"Saved CSV to {out_csv}")

    # Average across runs for plotting.
    avg = df.groupby("T").mean(numeric_only=True).reset_index()

        # Plot combined ECE as a function of standalone model ECE.
    plot_model_vs_comb_metric(
        avg=avg,
        x_metric="model_ECE_mass",
        y_metric="comb_ECE_mass",
        model_name=model_name,
        human_train_size=human_train_size,
        seed=seed,
        output_dir=output_dir,
        title_suffix="Combined ECE vs Model ECE",
    )

    # Width-binned ECE version, for robustness.
    plot_model_vs_comb_metric(
        avg=avg,
        x_metric="model_ECE_width",
        y_metric="comb_ECE_width",
        model_name=model_name,
        human_train_size=human_train_size,
        seed=seed,
        output_dir=output_dir,
        title_suffix="Combined ECE width vs Model ECE width",
    )

    # Classwise ECE version.
    plot_model_vs_comb_metric(
        avg=avg,
        x_metric="model_cwECE_mass",
        y_metric="comb_cwECE_mass",
        model_name=model_name,
        human_train_size=human_train_size,
        seed=seed,
        output_dir=output_dir,
        title_suffix="Combined cwECE vs Model cwECE",
    )

    # NLL version. This is useful for checking overconfidence.
    plot_model_vs_comb_metric(
        avg=avg,
        x_metric="model_NLL",
        y_metric="comb_NLL",
        model_name=model_name,
        human_train_size=human_train_size,
        seed=seed,
        output_dir=output_dir,
        title_suffix="Combined NLL vs Model NLL",
    )

    # Combined accuracy as a function of standalone model ECE.
    # No y=x line because ECE and accuracy are different quantities.
    plot_metric_vs_metric_no_diag(
        avg=avg,
        x_metric="model_ECE_mass",
        y_metric="comb_acc",
        model_name=model_name,
        human_train_size=human_train_size,
        seed=seed,
        output_dir=output_dir,
        title_suffix="Combined Accuracy vs Model ECE",
    )

    # Optional robustness version using width-binned ECE.
    plot_metric_vs_metric_no_diag(
        avg=avg,
        x_metric="model_ECE_width",
        y_metric="comb_acc",
        model_name=model_name,
        human_train_size=human_train_size,
        seed=seed,
        output_dir=output_dir,
        title_suffix="Combined Accuracy vs Model ECE width",
    )
    """
    plot_model_vs_comb_metric(
        avg=avg,
        x_metric="model_acc",
        y_metric="comb_acc",
        model_name=model_name,
        human_train_size=human_train_size,
        seed=seed,
        output_dir=output_dir,
        title_suffix="Combined Accuracy vs Model Accuracy",
    )
    
    # Plot ECE.
    plt.figure()
    plt.plot(avg["T"], avg["model_ECE_mass"], marker="o", label="Model ECE")
    plt.plot(avg["T"], avg["comb_ECE_mass"], marker="o", label="Combined ECE")
    plt.xscale("log")
    plt.xlabel("Fixed temperature T")
    plt.ylabel("ECE mass")
    plt.title(f"{model_name}: ECE vs fixed T")
    plt.legend()
    plt.tight_layout()

    out_fig = os.path.join(
        output_dir,
        f"{model_name}_ECE_vs_T_h{human_train_size}_seed{seed}.png"
    )
    plt.savefig(out_fig, dpi=200)
    print(f"Saved plot to {out_fig}")
    plt.close()

    # Plot NLL.
    plt.figure()
    plt.plot(avg["T"], avg["model_NLL"], marker="o", label="Model NLL")
    plt.plot(avg["T"], avg["comb_NLL"], marker="o", label="Combined NLL")
    plt.xscale("log")
    plt.xlabel("Fixed temperature T")
    plt.ylabel("NLL")
    plt.title(f"{model_name}: NLL vs fixed T")
    plt.legend()
    plt.tight_layout()

    out_fig = os.path.join(
        output_dir,
        f"{model_name}_NLL_vs_T_h{human_train_size}_seed{seed}.png"
    )
    plt.savefig(out_fig, dpi=200)
    print(f"Saved plot to {out_fig}")
    plt.close()

    # Plot classwise ECE.
    plt.figure()
    plt.plot(avg["T"], avg["model_cwECE_mass"], marker="o", label="Model cwECE")
    plt.plot(avg["T"], avg["comb_cwECE_mass"], marker="o", label="Combined cwECE")
    plt.xscale("log")
    plt.xlabel("Fixed temperature T")
    plt.ylabel("cwECE mass")
    plt.title(f"{model_name}: classwise ECE vs fixed T")
    plt.legend()
    plt.tight_layout()

    out_fig = os.path.join(
        output_dir,
        f"{model_name}_cwECE_vs_T_h{human_train_size}_seed{seed}.png"
    )
    plt.savefig(out_fig, dpi=200)
    print(f"Saved plot to {out_fig}")
    plt.close()
    """

    # Print best temperatures.
    print("\nBest T summary:")
    for metric in ["model_ECE_mass", "comb_ECE_mass", "model_NLL", "comb_NLL", "model_acc", "comb_acc"]:
        if "acc" in metric:
            best_row = avg.loc[avg[metric].idxmax()]
        else:
            best_row = avg.loc[avg[metric].idxmin()]
        print(f"{metric}: best T = {best_row['T']}, value = {best_row[metric]:.6f}")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="resnet-110",
        choices=["r_low_acc", "resnet-110", "preresnet-110", "densenet-bc-L190-k40"],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_runs", type=int, default=5)
    parser.add_argument("--test_size", type=float, default=0.3)
    parser.add_argument(
        "--human_train_size",
        type=int,
        default=-1,
        help="Number of labeled examples used to estimate human confusion matrix. -1 means all training data.",
    )
    parser.add_argument("--output_dir", type=str, default="output/manual_temperature_sweep")
    args = parser.parse_args()

    run_one_model(
        model_name=args.model,
        seed=args.seed,
        n_runs=args.n_runs,
        test_size=args.test_size,
        human_train_size=args.human_train_size,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()