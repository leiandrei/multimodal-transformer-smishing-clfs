import os
from typing import Any, Dict
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sns.set_style("whitegrid")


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
                digits=4
            ),
        }
        print(metrics["report"])
        print(f"ROC-AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f}")
        return metrics
    except Exception as exc:
        raise RuntimeError(f"Metric computation failed: {exc}") from exc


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
            np.linspace(y_min, y_max, 250)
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