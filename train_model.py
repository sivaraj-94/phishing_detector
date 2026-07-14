"""
Model Training & Comparison
============================
Trains and compares three ML classifiers for phishing URL detection:
  - Logistic Regression  (fast baseline)
  - Random Forest        (ensemble, handles non-linear patterns)
  - XGBoost              (gradient boosting, usually best accuracy)

Outputs accuracy, classification report, confusion matrix, and feature
importance. Saves the best model to disk for the web app.
"""

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (accuracy_score, classification_report,
                                     confusion_matrix, roc_auc_score,
                                     roc_curve)
from sklearn.preprocessing   import StandardScaler
from xgboost                 import XGBClassifier

from generate_dataset  import build_dataset
from feature_extractor import extract_features

os.makedirs('model',  exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('data',   exist_ok=True)

FEATURE_COLS = [
    'url_length', 'has_https', 'num_dots', 'num_hyphens', 'num_slashes',
    'keyword_count', 'has_ip', 'has_at_symbol', 'has_double_slash',
    'subdomain_count', 'domain_length', 'path_length', 'query_params',
    'domain_entropy', 'unusual_tld',
]


# ─────────────────────────────────────────
# 1. Load or Generate Dataset
# ─────────────────────────────────────────
print("=" * 55)
print("STEP 1 — Dataset")
print("=" * 55)

csv_path = 'data/phishing_dataset.csv'
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print(f"Loaded existing dataset: {df.shape}")
else:
    df = build_dataset(n_legit=1500, n_phishing=1500)
    df.to_csv(csv_path, index=False)
    print(f"Generated & saved: {df.shape}")

X = df[FEATURE_COLS]
y = df['label']

print(f"\nClass distribution:\n{y.value_counts().rename({0:'Legitimate', 1:'Phishing'})}")


# ─────────────────────────────────────────
# 2. Train / Test Split
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 2 — Train/Test Split (80/20)")
print("=" * 55)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# Scale features for Logistic Regression
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ─────────────────────────────────────────
# 3. Define Models
# ─────────────────────────────────────────
models = {
    'Logistic Regression': (
        LogisticRegression(max_iter=1000, random_state=42),
        X_train_sc, X_test_sc
    ),
    'Random Forest': (
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        X_train, X_test
    ),
    'XGBoost': (
        XGBClassifier(n_estimators=100, random_state=42,
                      eval_metric='logloss', verbosity=0),
        X_train, X_test
    ),
}

results  = {}
trained  = {}

# ─────────────────────────────────────────
# 4. Train & Evaluate Each Model
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 3 — Training & Evaluation")
print("=" * 55)

for name, (model, Xtr, Xte) in models.items():
    print(f"\n--- {name} ---")
    model.fit(Xtr, y_train)
    y_pred  = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    cv_sc   = cross_val_score(model, Xtr, y_train, cv=5, scoring='accuracy')

    print(f"  Accuracy         : {acc*100:.2f}%")
    print(f"  ROC-AUC          : {auc:.4f}")
    print(f"  5-fold CV mean   : {cv_sc.mean()*100:.2f}% ± {cv_sc.std()*100:.2f}%")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Legitimate','Phishing'])}")

    results[name] = {
        'model': model, 'acc': acc, 'auc': auc,
        'cv_mean': cv_sc.mean(), 'y_pred': y_pred, 'y_proba': y_proba,
    }
    trained[name] = model


# ─────────────────────────────────────────
# 5. Identify Best Model
# ─────────────────────────────────────────
best_name  = max(results, key=lambda n: results[n]['auc'])
best_model = results[best_name]['model']
best_Xtr, best_Xte = models[best_name][1], models[best_name][2]

print("\n" + "=" * 55)
print(f"BEST MODEL: {best_name}  (AUC = {results[best_name]['auc']:.4f})")
print("=" * 55)


# ─────────────────────────────────────────
# 6. Save Best Model + Scaler
# ─────────────────────────────────────────
with open('model/phishing_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('model/best_model_name.txt', 'w') as f:
    f.write(best_name)
with open('model/feature_cols.pkl', 'wb') as f:
    pickle.dump(FEATURE_COLS, f)

print(f"Saved → model/phishing_model.pkl  ({best_name})")


# ─────────────────────────────────────────
# 7. Visualisations
# ─────────────────────────────────────────
COLORS = {'Logistic Regression': '#6c63ff',
          'Random Forest':       '#1d9e75',
          'XGBoost':             '#d85a30'}

# ── 7a. Confusion Matrices ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Legitimate', 'Phishing'],
                yticklabels=['Legitimate', 'Phishing'])
    ax.set_title(name)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig('static/confusion_matrices.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved → static/confusion_matrices.png")

# ── 7b. Accuracy Comparison Bar Chart ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
names   = list(results.keys())
accs    = [results[n]['auc'] * 100 for n in names]
bars    = ax.bar(names, accs, color=[COLORS[n] for n in names],
                 width=0.5, edgecolor='white')
ax.set_ylim(80, 100)
ax.set_ylabel('ROC-AUC Score (%)')
ax.set_title('Model Comparison — ROC-AUC')
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{val:.2f}%', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('static/model_comparison.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved → static/model_comparison.png")

# ── 7c. ROC Curves ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    ax.plot(fpr, tpr, label=f"{name}  (AUC={res['auc']:.3f})",
            color=COLORS[name], linewidth=2)
ax.plot([0,1],[0,1], 'k--', linewidth=1, label='Random baseline')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('static/roc_curves.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved → static/roc_curves.png")

# ── 7d. Feature Importance (Random Forest) ────────────────────────────────────
rf_model = trained['Random Forest']
importances = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS)
importances = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.barh(importances.index, importances.values,
               color='#1d9e75', edgecolor='white')
ax.set_xlabel('Feature Importance')
ax.set_title('Feature Importance — Random Forest')
plt.tight_layout()
plt.savefig('static/feature_importance.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved → static/feature_importance.png")

print("\nAll training complete!")
print("Run: python app.py   →   http://localhost:5000")
