"""End-of-Turn prediction pipeline.

Trains an advanced Ensemble (VotingClassifier) on the English dataset, 
then predicts p_eot on the target (potentially unseen) dataset. 
No target leakage: labels from the test set are never used during training.
"""
import argparse
import csv
import os
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest

from starter.features import load_wav, extract_features

warnings.filterwarnings("ignore", category=UserWarning)

TRAIN_DIR = "eot_data/english"


def load_data(data_dir, need_labels=True):
    """Load audio features for every pause in a directory.

    Args:
        data_dir: Path to a folder containing labels.csv and audio/.
        need_labels: If True, also returns y (labels). Set False when
                     labels should not be used (test-time prediction).

    Returns:
        X: (N, num_features) feature matrix
        y: (N,) label array (only if need_labels=True, else None)
        groups: list of turn_id strings
        keys: list of (turn_id, pause_index) tuples
    """
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    cache = {}
    X, y, groups, keys = [], [], [], []
    for r in rows:
        path = os.path.join(data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        feat = extract_features(x, sr, float(r["pause_start"]),
                                float(r["pause_index"]))
        X.append(feat)
        if need_labels:
            y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))

    X = np.array(X)
    y = np.array(y) if need_labels else None
    return X, y, groups, keys


def make_classifier():
    """Create a robust soft-voting ensemble wrapped in dimensionality reduction."""
    # Relaxed regularization since SelectKBest will limit features to 15
    model_a = HistGradientBoostingClassifier(
        max_depth=3,               # Increased from 2
        min_samples_leaf=15,       # Decreased from 30
        l2_regularization=5.0,     
        learning_rate=0.01,        
        class_weight='balanced',
        random_state=42
    )
    
    model_b = RandomForestClassifier(
        n_estimators=100, 
        max_depth=3,               # Increased from 2
        min_samples_leaf=15,       # Decreased from 30
        class_weight='balanced', 
        random_state=42,
        n_jobs=-1
    )
    
    # Logistic Regression using RobustScaler for outlier resistance
    model_c = make_pipeline(
        RobustScaler(), 
        LogisticRegression(
            C=0.01, 
            class_weight='balanced', 
            max_iter=1000,
            random_state=42
        )
    )
    
    ensemble = VotingClassifier(
        estimators=[('hgb', model_a), ('rf', model_b), ('lr', model_c)],
        voting='soft'
    )

    # Master pipeline: Select top 15 features -> Ensemble
    return make_pipeline(
        SelectKBest(k=15),
        ensemble
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True,
                    help="Folder to predict on (e.g. eot_data/hindi)")
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    # ---- Step 1: Train on English ----
    print(f"Loading TRAINING data from {TRAIN_DIR}...")
    X_train, y_train, _, _ = load_data(TRAIN_DIR, need_labels=True)
    print(f"  {len(y_train)} pauses, {y_train.sum()} eot / "
          f"{(1 - y_train).sum()} hold")

    print("Training Master Pipeline (SelectKBest + Ensemble)...")
    clf = make_classifier()
    clf.fit(X_train, y_train)

    # ---- Step 2: Predict on target (unseen) data ----
    print(f"Loading TEST data from {args.data_dir}...")
    X_test, _, _, keys_test = load_data(args.data_dir, need_labels=False)
    print(f"  {len(keys_test)} pauses to predict")

    # Raw probability of end-of-turn
    p = clf.predict_proba(X_test)[:, 1]

    # ---- Step 3: Write predictions ----
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys_test, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])

    print(f"wrote {len(keys_test)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
