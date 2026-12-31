from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
OUTPUT_ROOT = EXPERIMENT_ROOT / "statistics"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261129


def bootstrap_cluster_metric(predictions, replicates):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    recordings = np.asarray(sorted(predictions["recording_id"].unique()))
    grouped = {
        recording_id: group[["y_true", "score"]].to_numpy()
        for recording_id, group in predictions.groupby("recording_id")
    }
    metrics = []
    for _ in range(replicates):
        sampled = rng.choice(recordings, size=len(recordings), replace=True)
        values = np.concatenate([grouped[recording_id] for recording_id in sampled])
        target = values[:, 0].astype(int)
        score = values[:, 1]
        metrics.append(
            (
                roc_auc_score(target, score),
                average_precision_score(target, score),
            )
        )
    return np.asarray(metrics)


def interval(values):
    return [
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    ]


def paired_window_analysis(dataset):
    rf_path = EXPERIMENT_ROOT / "rf" / f"{dataset}__LOSO" / "fold_metrics.csv"
    cnn_path = EXPERIMENT_ROOT / "cnn" / f"{dataset}__LOSO" / "fold_metrics.csv"
    rf_folds = pd.read_csv(rf_path, encoding="utf-8-sig")
    cnn_folds = pd.read_csv(cnn_path, encoding="utf-8-sig")
    merged = rf_folds[["fold_id", "auroc", "auprc"]].merge(
        cnn_folds[["fold_id", "auroc", "auprc"]],
        on="fold_id",
        suffixes=("_rf", "_cnn"),
        validate="one_to_one",
    )
    result = {"folds": int(len(merged))}
    for metric in ("auroc", "auprc"):
        differences = merged[f"{metric}_rf"] - merged[f"{metric}_cnn"]
        test = wilcoxon(
            merged[f"{metric}_rf"],
            merged[f"{metric}_cnn"],
            alternative="two-sided",
            zero_method="wilcox",
        )
        result[metric] = {
            "rf_mean": float(merged[f"{metric}_rf"].mean()),
            "rf_std": float(merged[f"{metric}_rf"].std(ddof=1)),
            "cnn_mean": float(merged[f"{metric}_cnn"].mean()),
            "cnn_std": float(merged[f"{metric}_cnn"].std(ddof=1)),
            "paired_difference_mean": float(differences.mean()),
            "wilcoxon_statistic": float(test.statistic),
            "wilcoxon_p": float(test.pvalue),
        }

    rf_predictions = pd.read_csv(
        EXPERIMENT_ROOT
        / "rf"
        / f"{dataset}__LOSO"
        / "oof_window_predictions.csv",
        encoding="utf-8-sig",
    )
    cnn_predictions = pd.read_csv(
        EXPERIMENT_ROOT
        / "cnn"
        / f"{dataset}__LOSO"
        / "oof_window_predictions.csv",
        encoding="utf-8-sig",
    )
    rf_bootstrap = bootstrap_cluster_metric(
        rf_predictions,
        BOOTSTRAP_REPLICATES,
    )
    cnn_bootstrap = bootstrap_cluster_metric(
        cnn_predictions,
        BOOTSTRAP_REPLICATES,
    )
    result["cluster_bootstrap"] = {}
    for index, metric in enumerate(("auroc", "auprc")):
        difference = rf_bootstrap[:, index] - cnn_bootstrap[:, index]
        result["cluster_bootstrap"][metric] = {
            "rf_95ci": interval(rf_bootstrap[:, index]),
            "cnn_95ci": interval(cnn_bootstrap[:, index]),
            "rf_minus_cnn_95ci": interval(difference),
            "bootstrap_two_sided_sign_p": float(
                2 * min(np.mean(difference <= 0), np.mean(difference >= 0))
            ),
        }
    return result


def event_bootstrap():
    recording_metrics = pd.read_csv(
        EXPERIMENT_ROOT
        / "rf_nested"
        / "mm-ADL__LOSO"
        / "event_recording_metrics.csv",
        encoding="utf-8-sig",
    )
    event_details = pd.read_csv(
        EXPERIMENT_ROOT
        / "rf_nested"
        / "mm-ADL__LOSO"
        / "event_details.csv",
        encoding="utf-8-sig",
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = {}
    for target, frame in recording_metrics.groupby(
        "target_false_alarms_per_hour",
        sort=True,
    ):
        frame = frame.copy()
        recordings = frame["recording_id"].to_numpy()
        delay_frame = event_details.loc[
            np.isclose(
                event_details["target_false_alarms_per_hour"],
                target,
            )
        ]
        detections_by_recording = {
            recording_id: group.loc[group["detected"], "detection_delay_s"].to_numpy()
            for recording_id, group in delay_frame.groupby("recording_id")
        }
        recalls = []
        false_alarm_rates = []
        delays = []
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled = rng.choice(recordings, size=len(recordings), replace=True)
            sample = frame.set_index("recording_id").loc[sampled]
            events = sample["events"].sum()
            detected = sample["detected_events"].sum()
            hours = sample["hours"].sum()
            recalls.append(detected / events if events else np.nan)
            false_alarm_rates.append(
                sample["false_alarm_episodes"].sum() / hours if hours else np.nan
            )
            sampled_delays = np.concatenate(
                [
                    detections_by_recording.get(recording_id, np.array([]))
                    for recording_id in sampled
                ]
            )
            if len(sampled_delays):
                delays.append(np.median(sampled_delays))
        results[str(float(target))] = {
            "event_recall_95ci": interval(np.asarray(recalls)),
            "false_alarms_per_hour_95ci": interval(
                np.asarray(false_alarm_rates)
            ),
            "median_detection_delay_95ci": interval(np.asarray(delays)),
        }
    return results


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    report = {
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_unit": "recording cluster",
        "datasets": {
            dataset: paired_window_analysis(dataset)
            for dataset in ("mm-ADL", "mm-ADL-Home")
        },
        "oob_calibrated_events": event_bootstrap(),
    }
    (OUTPUT_ROOT / "statistics_v2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
