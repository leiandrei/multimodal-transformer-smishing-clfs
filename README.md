# Localized Filipino SMS Smishing Detection via Multi-Modal Transformer Architecture

A leak-free, late-fusion **Multi-Modal Transformer Classifier** designed to detect localized Filipino SMS smishing attacks (`1`) versus legitimate messages (`0`). The architecture combines contextual token representations from a custom Multi-Head Self-Attention Encoder with 13 domain-engineered structural and lexical SMS features, evaluated via **5-fold `StratifiedGroupKFold`** and **Out-Of-Fold (OOF) Platt Probability Calibration**.

---

## Table of Contents
1. [Problem Statement & Localization Context](#1-problem-statement--localization-context)
2. [Architecture Overview](#2-architecture-overview)
3. [Project Structure](#3-project-structure)
4. [Dataset & Engineered Features](#4-dataset--engineered-features)
5. [Validation & Calibration Methodology](#5-validation--calibration-methodology)
6. [Experimental Results](#6-experimental-results)
7. [Tiered Deployment Policy](#7-tiered-deployment-policy)
8. [Installation & Usage](#8-installation--usage)

---

## 1. Problem Statement & Localization Context

SMS smishing campaigns in the Philippines frequently blend English, Tagalog, and Taglish social engineering cues (e.g., e-wallet account verification alerts, parcel delivery notices, prize/loan lures, OTP harvesting, and typosquatted or shortened URLs). Standard bag-of-words or pure token-level models often lose high-signal structural indicators when obfuscated links, leetspeak, or abnormal casing are mapped to out-of-vocabulary (`<OOV>`) tokens.

This project addresses binary SMS smishing classification ($N = 2,432$ records; $41.78\%$ smishing, $58.22\%$ legitimate) by fusing **self-attention sequence modeling** with **explicit structural domain features**, while preventing campaign-template data leakage across train and validation splits.

---

## 2. Architecture Overview

Rather than a sequence-to-sequence Encoder-Decoder model (which is designed for text generation), this system uses an **Encoder-Only Multi-Modal Transformer** optimized for lightweight local CPU training:

```mermaid
flowchart TD
    subgraph TEXT["Text branch"]
        A["Raw SMS text<br/>max_len = 100"] --> B["PositionalEmbedding (64-d)<br/>Token + learned position"]
        B --> ENC
        subgraph ENC["TransformerEncoderBlock × 2"]
            direction TB
            C["4-head self-attention<br/>PAD masked (-1e9)"] --> D["Residual + LayerNorm"]
            D --> E["Feed-forward<br/>(128-d, GELU)"]
            E --> F["Residual + LayerNorm"]
        end
        ENC --> G["Masked average pooling<br/>(64-d)"]
    end

    subgraph TAB["Tabular branch"]
        H["13 engineered features"] --> I["StandardScaler<br/>(fit on train)"]
        I --> J["Dense(32, GELU)<br/>+ LayerNorm"]
        J --> K["Dropout (0.35)<br/>32-d output"]
    end

    G --> L["Concatenate (96-d)"]
    K --> L
    L --> M["Fusion Dense(32, GELU)<br/>Dropout (0.30)"]
    M --> N["Dense(1, sigmoid)"]
    N --> O["Platt calibration"]
    O --> P(["P(smishing)"])

    classDef text fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef tab fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    classDef head fill:#EFEFEF,stroke:#5E5E5E,color:#2C2C2C
    class A,B,C,D,E,F,G text
    class H,I,J,K tab
    class L,M,N,O,P head
```

### Key Architectural Choices
* **Masked Multi-Head Self-Attention (`src/self_attention.py`):** Applies $-\infty$ (`-1e9`) pre-softmax masking to `<PAD>` (`0`) positions so padding tokens never dilute attention weights on short SMS messages.
* **Masked Average Pooling (`src/encoder.py`):** Aggregates sequence states strictly over non-padded token positions before fusion.
* **Asymmetric Regularization:** Applies heavier dropout (`0.35`) to the tabular projection branch so the model learns deep linguistic patterns from the Transformer rather than relying solely on heuristic flags (e.g., `has_url`) when encountering linkless social-engineering attacks.

---

## 3. Project Structure

```text
├── data/
│   └── modeling_data.csv                 # Cleaned & deduplicated Filipino SMS dataset
├── src/
│   ├── self_attention.py                 # Scaled dot-product MultiHeadSelfAttention layer
│   ├── encoder.py                        # PositionalEmbedding, EncoderBlocks & MultimodalClassifier
│   └── evaluation.py                     # Metrics, OOF Platt calibration, confidence sweeps & plots
├── artifacts/
│   ├── cv_fold_metrics.csv               # Fold-by-fold validation metrics (5 folds)
│   ├── raw_threshold_confidence.csv      # Raw OOF metrics across thresholds (0.50, 0.75, 0.95)
│   ├── calibrated_threshold_confidence.csv # Platt-calibrated metrics across thresholds
│   ├── oof_confusion_matrix.png          # Out-of-fold confusion matrix (tau = 0.50)
│   ├── oof_roc_pr_curves.png             # OOF ROC-AUC and Precision-Recall curves
│   ├── oof_confidence_analysis.png       # Threshold trade-offs, class densities & reliability diagram
│   └── oof_decision_boundary.png         # 2D PCA projection of 32-d fused latent embeddings
├── main.py                               # 5-fold StratifiedGroupKFold training & evaluation pipeline
└── README.md
```

---

## 4. Dataset & Engineered Features

* **Total Records:** $2,432$ SMS messages ($1,016$ Smishing / $1,416$ Legitimate)
* **Grouping Key:** `dedup_group_id` clusters near-duplicate campaign variants so all variations of a smishing template remain isolated within a single cross-validation fold.
* **Tabular Feature Branch (13 Features):**
  * **URL & Contact Indicators:** `has_url`, `has_url_shortened`, `typo_squatting`, `has_phone_in_text`
  * **Social Engineering & Lure Signals:** `has_money_mention`, `has_otp`, `urgency`
  * **Obfuscation & Lexical Statistics:** `has_leetspeaks`, `uppercase_ratio`, `exclamation_count`, `punctuation_count`, `word_count`, `text_count`

---

## 5. Validation & Calibration Methodology

1. **Leak-Free `StratifiedGroupKFold` ($k = 5$):** Preserves the exact class ratio across folds while guaranteeing zero `dedup_group_id` overlap between training and validation splits.
2. **Per-Fold Preprocessing Isolation:** `Tokenizer` (`num_words=10000`, `<OOV>`), `StandardScaler`, and `compute_class_weight("balanced")` are fit strictly on each training fold before transforming validation data.
3. **Out-Of-Fold Platt Calibration:** Because `class_weight="balanced"` shifts raw sigmoid outputs upward relative to true empirical posterior probabilities, an OOF logistic calibrator (`LogisticRegression`) is fit on training-fold logits and applied to validation-fold logits.

---

## 6. Experimental Results

### Cross-Validation Performance ($\tau = 0.50$)

| Evaluation Regime | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold CV Mean $\pm$ Std (Raw)** | $0.9391 \pm 0.0118$ | $0.9180 \pm 0.0543$ | $0.9439 \pm 0.0524$ | $0.9284 \pm 0.0125$ | $0.9846 \pm 0.0062$ | $0.9773 \pm 0.0106$ |
| **Pooled Raw OOF ($N = 2,432$)** | 0.9391 | 0.9133 | 0.9439 | 0.9284 | 0.9784 | 0.9659 |
| **Pooled Platt-Calibrated OOF ($N = 2,432$)** | 0.9354 | 0.9142 | 0.9331 | 0.9235 | 0.9784 | 0.9659 |

### Multi-Threshold Confidence Analysis (Platt-Calibrated OOF)

| Threshold ($\tau$) | Precision | Recall (TPR) | Specificity (TNR) | F1-Score | FPR | FNR | TP / FP / TN / FN | Flagged Traffic | Mean Flagged Conf. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.50** | 0.9142 | 0.9331 | 0.9371 | 0.9235 | 0.0629 | 0.0669 | 948 / 89 / 1,327 / 68 | 42.64% (1,037) | 0.9217 |
| **0.75** | 0.9359 | 0.8760 | 0.9569 | 0.9049 | 0.0431 | 0.1240 | 890 / 61 / 1,355 / 126 | 39.10% (951) | 0.9473 |
| **0.95** | 0.9750 | 0.5748 | 0.9894 | 0.7232 | 0.0106 | 0.4252 | 584 / 15 / 1,401 / 432 | 24.63% (599) | 0.9767 |

---

## 7. Tiered Deployment Policy

Because a single hard cutoff at $\tau = 0.95$ misses $42.52\%$ of smishing attacks while $\tau = 0.50$ produces a $6.29\%$ false positive rate, production deployment should apply a **two-tier confidence routing policy** on calibrated probabilities:

* **Tier 1 — Auto-Block ($p \ge 0.95$):** Silently blocks ultra-high-confidence smishing at the carrier or messaging gateway level (**$97.50\%$ precision**, **$1.06\%$ FPR**; only $15 / 1,416$ legitimate messages affected).
* **Tier 2 — Quarantine / User Warning Banner ($0.50 \le p < 0.95$):** Delivers the message with a prominent visual smishing warning and disabled links, capturing an additional **$35.83\%$** of total attacks to preserve **$93.31\%$ overall recall**.
* **Tier 3 — Pass ($p < 0.50$):** Delivers legitimate SMS traffic normally (**$93.71\%$ specificity**).

---

## 8. Installation & Usage

### Prerequisites
* Python 3.9+
* TensorFlow / Keras (`>=2.13`)
* `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`

### Setup & Execution
```bash
# Install dependencies
pip install tensorflow numpy pandas scikit-learn scipy matplotlib seaborn

# Place your dataset at data/modeling_data.csv (requires 'text', 'target', 'dedup_group_id', and engineered columns)
python main.py
```

Running `main.py` executes 5-fold `StratifiedGroupKFold` training, runs OOF Platt calibration, prints fold-level and threshold sweep tables to stdout, and exports all evaluation plots and CSV summaries to `artifacts/`.