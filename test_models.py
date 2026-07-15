import csv, os, numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from starter.features import load_wav, extract_features
import warnings
warnings.filterwarnings("ignore")

def load_data(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    X, y = [], []
    for r in rows:
        path = os.path.join(data_dir, r["audio_file"])
        x, sr = load_wav(path)
        feat = extract_features(x, sr, float(r["pause_start"]), float(r["pause_index"]))
        X.append(feat)
        y.append(1 if r["label"] == "eot" else 0)
    return np.array(X), np.array(y)

print("Loading English...")
X_en, y_en = load_data("eot_data/english")
print("Loading Hindi...")
X_hi, y_hi = load_data("eot_data/hindi")

models = {
    "RF_Heavy_Reg": RandomForestClassifier(n_estimators=100, max_depth=2, min_samples_leaf=20, class_weight="balanced", random_state=42),
    "Logistic_Reg": make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", random_state=42)),
    "HistGB_Heavy_Reg": HistGradientBoostingClassifier(max_depth=2, min_samples_leaf=20, l2_regularization=10.0, learning_rate=0.01, class_weight="balanced", random_state=42)
}

for name, clf in models.items():
    clf.fit(X_en, y_en)
    p_en = clf.predict_proba(X_en)[:, 1]
    p_hi = clf.predict_proba(X_hi)[:, 1]
    print(f"\n{name}:")
    print(f"  English AUC (Train): {roc_auc_score(y_en, p_en):.3f}")
    print(f"  Hindi AUC (Test):  {roc_auc_score(y_hi, p_hi):.3f}")
