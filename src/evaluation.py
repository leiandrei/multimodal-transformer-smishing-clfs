import os
from typing import Any, Dict, Sequence, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sns.set_style("whitegrid")


def calibrate_oof_probabilities(
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    oof_probs: np.ndarray,
    y_true: np.ndarray
) -> np.ndarray:
    try:
        clipped = np.clip(oof_probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        calibrated = np.zeros_like(oof_probs, dtype=np.float32)

        for train_idx, val_idx in splits:
            calibrator = LogisticRegression(random_state=42)
            calibrator.fit(logits[train_idx], y_true[train_idx])
            calibrated[val_idx] = calibrator.predict_proba(logits[val_idx])[:, 1]

        return calibrated
    except Exception as exc:
        raise RuntimeError(f"Out-of-fold probability calibration failed: {exc}") from exc


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> float:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)

    for idx in range(n_bins):
        lower, upper = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            in_bin = (y_prob >= lower) & (y_prob <= upper)
        else:
            in_bin = (y_prob >= lower) & (y_prob < upper)

        bin_count = int(np.sum(in_bin))
        if bin_count > 0:
            bin_acc = float(np.mean(y_true[in_bin]))
            bin_conf = float(np.mean(y_prob[in_bin]))
            ece += (bin_count / n_total) * abs(bin_acc - bin_conf)

    return float(ece)


def evaluate_probability_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str = "OOF Probabilities",
    n_bins: int = 10
) -> Dict[str, float]:
    try:
        pos_probs = y_prob[y_true == 1]
        neg_probs = y_prob[y_true == 0]

        u_stat, p_val = mannwhitneyu(pos_probs, neg_probs, alternative="greater")
        rank_biserial = float((2.0 * u_stat) / (len(pos_probs) * len(neg_probs)) - 1.0)

        results: Dict[str, float] = {
            "brier_score": float(brier_score_loss(y_true, y_prob)),
            "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6))),
            "ece": compute_expected_calibration_error(y_true, y_prob, n_bins=n_bins),
            "median_conf_smishing": float(np.median(pos_probs)),
            "iqr_conf_smishing": float(
                np.percentile(pos_probs, 75) - np.percentile(pos_probs, 25)
            ),
            "median_conf_legit": float(np.median(neg_probs)),
            "iqr_conf_legit": float(
                np.percentile(neg_probs, 75) - np.percentile(neg_probs, 25)
            ),
            "mann_whitney_u": float(u_stat),
            "mann_whitney_p": float(p_val),
            "rank_biserial_r": rank_biserial,
        }

        print(f"\n=== Calibration & Confidence Separation ({label}) ===")
        print(
            f"Brier Score: {results['brier_score']:.4f} | "
            f"Log-Loss: {results['log_loss']:.4f} | "
            f"ECE ({n_bins} bins): {results['ece']:.4f}"
        )
        print(
            f"Smishing Median Conf: {results['median_conf_smishing']:.4f} "
            f"(IQR: {results['iqr_conf_smishing']:.4f}) | "
            f"Legit Median Conf: {results['median_conf_legit']:.4f} "
            f"(IQR: {results['iqr_conf_legit']:.4f})"
        )
        print(
            f"Mann-Whitney U: {results['mann_whitney_u']:.1f} "
            f"(p = {results['mann_whitney_p']:.4e}, r = {results['rank_biserial_r']:.4f})"
        )
        return results
    except Exception as exc:
        raise RuntimeError(f"Calibration and confidence analysis failed: {exc}") from exc


def evaluate_confidence_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float] = (0.50, 0.75, 0.95),
    label: str = "OOF Probabilities"
) -> pd.DataFrame:
    try:
        rows = []
        n_total = len(y_true)

        for tau in thresholds:
            y_pred = (y_prob >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

            precision = float(precision_score(y_true, y_pred, zero_division=0))
            recall = float(recall_score(y_true, y_pred, zero_division=0))
            specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            f1 = float(f1_score(y_true, y_pred, zero_division=0))
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
            flagged_count = int(tp + fp)
            flagged_pct = float((flagged_count / n_total) * 100.0)
            mean_flagged_conf = (
                float(np.mean(y_prob[y_pred == 1])) if flagged_count > 0 else 0.0
            )

            rows.append(
                {
                    "threshold": float(tau),
                    "precision": precision,
                    "recall": recall,
                    "specificity": specificity,
                    "f1": f1,
                    "fpr": fpr,
                    "fnr": fnr,
                    "tp": int(tp),
                    "fp": int(fp),
                    "tn": int(tn),
                    "fn": int(fn),
                    "flagged_count": flagged_count,
                    "flagged_pct": flagged_pct,
                    "mean_flagged_conf": mean_flagged_conf,
                }
            )

        results_df = pd.DataFrame(rows)
        print(f"\n=== Threshold Confidence Sweep ({label}) ===")
        print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        return results_df
    except Exception as exc:
        raise RuntimeError(f"Threshold confidence sweep failed: {exc}") from exc


def evaluate_classification(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    try:
        y_pred = (y_prob >= threshold).astype(int)
        metrics: Dict[str, Any] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_prob)),
            "pr_auc": float(average_precision_score(y_true, y_prob)),
            "report": classification_report(
                y_true,
                y_pred,
                target_names=["Legitimate (0)", "Smishing (1)"],
                digits=4,
            ),
        }
        print(metrics["report"])
        print(f"ROC-AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f}")
        return metrics
    except Exception as exc:
        raise RuntimeError(f"Metric computation failed: {exc}") from exc


def plot_confidence_analysis(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray,
    thresholds: Sequence[float] = (0.50, 0.75, 0.95),
    output_path: str = "artifacts/oof_confidence_analysis.png"
) -> None:
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        grid = np.linspace(0.05, 0.99, 95)
        precisions, recalls, f1s = [], [], []

        for tau in grid:
            preds = (calibrated_probs >= tau).astype(int)
            precisions.append(precision_score(y_true, preds, zero_division=0))
            recalls.append(recall_score(y_true, preds, zero_division=0))
            f1s.append(f1_score(y_true, preds, zero_division=0))

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        axes[0].plot(grid, precisions, label="Precision", linewidth=2)
        axes[0].plot(grid, recalls, label="Recall", linewidth=2)
        axes[0].plot(grid, f1s, label="F1-Score", linewidth=2)
        for tau in thresholds:
            axes[0].axvline(tau, color="black", linestyle="--", alpha=0.65)
            axes[0].text(tau + 0.01, 0.08, f"{tau:.2f}", rotation=90, fontsize=9)
        axes[0].set_xlabel("Decision Threshold")
        axes[0].set_ylabel("Score")
        axes[0].set_title("Calibrated Threshold Trade-Off Curve")
        axes[0].legend(loc="lower left")

        axes[1].hist(
            calibrated_probs[y_true == 0],
            bins=30,
            alpha=0.6,
            density=True,
            label="Legitimate (0)",
        )
        axes[1].hist(
            calibrated_probs[y_true == 1],
            bins=30,
            alpha=0.6,
            density=True,
            label="Smishing (1)",
        )
        for tau in thresholds:
            axes[1].axvline(tau, color="black", linestyle="--", alpha=0.65)
        axes[1].set_xlabel("Predicted Smishing Probability")
        axes[1].set_ylabel("Density")
        axes[1].set_title("Probability Confidence Distribution by Class")
        axes[1].legend(loc="upper center")

        raw_true, raw_pred = calibration_curve(y_true, raw_probs, n_bins=10, strategy="uniform")
        cal_true, cal_pred = calibration_curve(
            y_true, calibrated_probs, n_bins=10, strategy="uniform"
        )
        axes[2].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        axes[2].plot(raw_pred, raw_true, marker="o", linewidth=2, label="Raw OOF")
        axes[2].plot(cal_pred, cal_true, marker="s", linewidth=2, label="Platt-Calibrated OOF")
        axes[2].set_xlabel("Mean Predicted Confidence")
        axes[2].set_ylabel("Empirical Smishing Fraction")
        axes[2].set_title("Reliability Diagram (Calibration Curve)")
        axes[2].legend(loc="upper left")

        fig.tight_layout()
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
    except Exception as exc:
        raise RuntimeError(f"Failed to plot confidence analysis: {exc}") from exc


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str = "artifacts/confusion_matrix.png"
) -> None:
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Legitimate (0)", "Smishing (1)"],
            yticklabels=["Legitimate (0)", "Smishing (1)"],
            ax=ax,
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title("Transformer SMS Smishing Confusion Matrix")
        fig.tight_layout()
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
    except Exception as exc:
        raise RuntimeError(f"Failed to plot confusion matrix: {exc}") from exc


def plot_roc_and_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: str = "artifacts/roc_pr_curves.png"
) -> None:
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.4f})", linewidth=2)
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].set_title("ROC-AUC Curve")
        axes[0].legend(loc="lower right")

        axes[1].plot(recall, precision, label=f"PR Curve (AP = {pr_auc:.4f})", linewidth=2)
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].set_title("Precision-Recall Curve")
        axes[1].legend(loc="lower left")

        fig.tight_layout()
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
    except Exception as exc:
        raise RuntimeError(f"Failed to plot ROC and PR curves: {exc}") from exc


def plot_decision_boundary(
    embeddings: np.ndarray,
    y_true: np.ndarray,
    output_path: str = "artifacts/decision_boundary.png"
) -> None:
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        pca = PCA(n_components=2, random_state=42)
        reduced = pca.fit_transform(embeddings)

        probe = LogisticRegression(random_state=42)
        probe.fit(reduced, y_true)

        x_min, x_max = reduced[:, 0].min() - 0.5, reduced[:, 0].max() + 0.5
        y_min, y_max = reduced[:, 1].min() - 0.5, reduced[:, 1].max() + 0.5
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 250),
            np.linspace(y_min, y_max, 250),
        )
        grid_probs = probe.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1]
        grid_probs = grid_probs.reshape(xx.shape)

        fig, ax = plt.subplots(figsize=(8, 6))
        contour = ax.contourf(xx, yy, grid_probs, levels=25, cmap="RdBu_r", alpha=0.65)
        fig.colorbar(contour, ax=ax, label="Smishing Probability")
        ax.scatter(
            reduced[:, 0],
            reduced[:, 1],
            c=y_true,
            cmap="RdBu_r",
            edgecolors="k",
            s=25,
            alpha=0.85,
        )
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.set_title("2D PCA Projection of Transformer Embeddings & Decision Boundary")
        fig.tight_layout()
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
    except Exception as exc:
        raise RuntimeError(f"Failed to plot decision boundary: {exc}") from exc