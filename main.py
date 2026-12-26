import gc
from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.text import Tokenizer
from src.encoder import MultimodalTransformerClassifier
from src.evaluation import (
    calibrate_oof_probabilities,
    evaluate_classification,
    evaluate_confidence_thresholds,
    evaluate_probability_calibration,
    plot_confidence_analysis,
    plot_confusion_matrix,
    plot_decision_boundary,
    plot_roc_and_pr_curves,
)

ENGINEERED_FEATURES: List[str] = [
    "has_url",
    "has_money_mention",
    "has_phone_in_text",
    "exclamation_count",
    "uppercase_ratio",
    "has_otp",
    "urgency",
    "has_leetspeaks",
    "typo_squatting",
    "has_url_shortened",
    "punctuation_count",
    "word_count",
    "text_count",
]


def load_and_clean_data(
    filepath: str,
    feature_cols: Sequence[str]
) -> Tuple[pd.DataFrame, List[str]]:
    try:
        df = pd.read_csv(filepath)
        df = df.dropna(subset=["text", "target"]).reset_index(drop=True)
        df["text"] = df["text"].astype(str)
        df["target"] = df["target"].astype(int)

        available_features = [col for col in feature_cols if col in df.columns]
        for col in available_features:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        return df, available_features
    except Exception as exc:
        raise RuntimeError(f"Failed to load dataset from {filepath}: {exc}") from exc


def get_cv_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    try:
        y = df["target"].to_numpy()
        if "dedup_group_id" in df.columns:
            groups = df["dedup_group_id"].fillna(-1).to_numpy()
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )
            return list(splitter.split(df, y, groups=groups))

        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
        return list(splitter.split(df, y))
    except Exception as exc:
        raise RuntimeError(f"Cross-validation splitting failed: {exc}") from exc


def fit_tokenizer(train_texts: Sequence[str], num_words: int = 10000) -> Tokenizer:
    tokenizer = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def encode_texts(
    tokenizer: Tokenizer,
    texts: Sequence[str],
    max_len: int = 100
) -> np.ndarray:
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")


def scale_fold_tabular(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        scaler = StandardScaler()
        x_train_tab = scaler.fit_transform(
            train_df[feature_cols].to_numpy(dtype=np.float32)
        )
        x_val_tab = scaler.transform(
            val_df[feature_cols].to_numpy(dtype=np.float32)
        )
        return x_train_tab, x_val_tab
    except Exception as exc:
        raise RuntimeError(f"Tabular feature scaling failed: {exc}") from exc


def compute_balanced_weights(y_train: np.ndarray) -> Dict[int, float]:
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def train_fold_model(
    x_train_text: np.ndarray,
    x_train_tab: np.ndarray,
    y_train: np.ndarray,
    x_val_text: np.ndarray,
    x_val_tab: np.ndarray,
    y_val: np.ndarray,
    vocab_size: int,
    max_len: int = 100,
    fusion_dim: int = 32,
    epochs: int = 20,
    batch_size: int = 32,
    verbose: int = 0
) -> MultimodalTransformerClassifier:
    try:
        model = MultimodalTransformerClassifier(
            vocab_size=vocab_size,
            max_len=max_len,
            embed_dim=64,
            num_heads=4,
            ff_dim=128,
            num_layers=2,
            tab_dim=32,
            fusion_dim=fusion_dim,
            dropout_rate=0.3,
            tab_dropout_rate=0.35,
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[
                "accuracy",
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )
        model([x_train_text[:1], x_train_tab[:1]])

        callbacks = [
            EarlyStopping(
                monitor="val_auc",
                mode="max",
                patience=4,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-5,
            ),
        ]

        class_weights = compute_balanced_weights(y_train)
        model.fit(
            [x_train_text, x_train_tab],
            y_train,
            validation_data=([x_val_text, x_val_tab], y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=verbose,
        )
        return model
    except Exception as exc:
        raise RuntimeError(f"Fold model training failed: {exc}") from exc


def run_stratified_group_cv(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    n_splits: int = 5,
    max_len: int = 100,
    max_vocab: int = 10000,
    fusion_dim: int = 32,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[Tuple[np.ndarray, np.ndarray]]]:
    try:
        splits = get_cv_splits(df, n_splits=n_splits, random_state=random_state)
        n_samples = len(df)
        y_all = df["target"].to_numpy()

        oof_probs = np.zeros(n_samples, dtype=np.float32)
        oof_embeddings = np.zeros((n_samples, fusion_dim), dtype=np.float32)
        fold_records: List[Dict[str, float]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
            tf.keras.utils.set_random_seed(random_state + fold_idx)

            train_df = df.iloc[train_idx].reset_index(drop=True)
            val_df = df.iloc[val_idx].reset_index(drop=True)

            tokenizer = fit_tokenizer(train_df["text"].tolist(), num_words=max_vocab)
            vocab_size = min(max_vocab, len(tokenizer.word_index) + 1)

            x_train_text = encode_texts(tokenizer, train_df["text"].tolist(), max_len=max_len)
            y_train = train_df["target"].to_numpy()

            x_val_text = encode_texts(tokenizer, val_df["text"].tolist(), max_len=max_len)
            y_val = val_df["target"].to_numpy()

            x_train_tab, x_val_tab = scale_fold_tabular(train_df, val_df, feature_cols)

            model = train_fold_model(
                x_train_text=x_train_text,
                x_train_tab=x_train_tab,
                y_train=y_train,
                x_val_text=x_val_text,
                x_val_tab=x_val_tab,
                y_val=y_val,
                vocab_size=vocab_size,
                max_len=max_len,
                fusion_dim=fusion_dim,
            )

            val_probs = model.predict([x_val_text, x_val_tab], verbose=0).ravel()
            val_embeddings = model.encode(
                (tf.constant(x_val_text), tf.constant(x_val_tab))
            ).numpy()

            oof_probs[val_idx] = val_probs
            oof_embeddings[val_idx] = val_embeddings

            print(f"\n--- Fold {fold_idx}/{n_splits} Validation Metrics ---")
            fold_metrics = evaluate_classification(y_val, val_probs, threshold=0.5)
            fold_records.append(
                {
                    "fold": float(fold_idx),
                    "accuracy": fold_metrics["accuracy"],
                    "precision": fold_metrics["precision"],
                    "recall": fold_metrics["recall"],
                    "f1": fold_metrics["f1"],
                    "roc_auc": fold_metrics["roc_auc"],
                    "pr_auc": fold_metrics["pr_auc"],
                }
            )

            del model
            tf.keras.backend.clear_session()
            gc.collect()

        summary_df = pd.DataFrame(fold_records)
        print("\n=== 5-Fold StratifiedGroupKFold Summary (Mean +/- Std) ===")
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            mean_val = summary_df[metric].mean()
            std_val = summary_df[metric].std()
            print(f"{metric.upper():<10}: {mean_val:.4f} +/- {std_val:.4f}")

        print("\n=== Overall Out-Of-Fold (OOF) Classification Report ===")
        evaluate_classification(y_all, oof_probs, threshold=0.5)

        return oof_probs, oof_embeddings, summary_df, splits
    except Exception as exc:
        raise RuntimeError(f"StratifiedGroupKFold execution failed: {exc}") from exc


def main() -> None:
    thresholds = (0.50, 0.75, 0.95)
    df, available_features = load_and_clean_data(
        "data/modeling_data.csv",
        ENGINEERED_FEATURES,
    )
    y_all = df["target"].to_numpy()

    oof_probs, oof_embeddings, summary_df, splits = run_stratified_group_cv(
        df=df,
        feature_cols=available_features,
        n_splits=5,
        max_len=100,
        max_vocab=10000,
        fusion_dim=32,
        random_state=42,
    )

    calibrated_oof_probs = calibrate_oof_probabilities(splits, oof_probs, y_all)

    evaluate_probability_calibration(y_all, oof_probs, label="Raw OOF Probabilities")
    evaluate_probability_calibration(
        y_all, calibrated_oof_probs, label="Platt-Calibrated OOF Probabilities"
    )

    raw_threshold_df = evaluate_confidence_thresholds(
        y_all, oof_probs, thresholds=thresholds, label="Raw OOF Probabilities"
    )
    cal_threshold_df = evaluate_confidence_thresholds(
        y_all,
        calibrated_oof_probs,
        thresholds=thresholds,
        label="Platt-Calibrated OOF Probabilities",
    )

    summary_df.to_csv("artifacts/cv_fold_metrics.csv", index=False)
    raw_threshold_df.to_csv("artifacts/raw_threshold_confidence.csv", index=False)
    cal_threshold_df.to_csv("artifacts/calibrated_threshold_confidence.csv", index=False)

    plot_confidence_analysis(
        y_all,
        oof_probs,
        calibrated_oof_probs,
        thresholds=thresholds,
        output_path="artifacts/oof_confidence_analysis.png",
    )
    oof_preds = (calibrated_oof_probs >= 0.50).astype(int)
    plot_confusion_matrix(y_all, oof_preds, output_path="artifacts/oof_confusion_matrix.png")
    plot_roc_and_pr_curves(
        y_all, calibrated_oof_probs, output_path="artifacts/oof_roc_pr_curves.png"
    )
    plot_decision_boundary(
        oof_embeddings,
        y_all,
        output_path="artifacts/oof_decision_boundary.png",
    )

if __name__ == "__main__":
    main()