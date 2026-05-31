# ============================================================
#  MAJOR PROJECT: CREDIT CARD FRAUD DETECTION
#  PDF Instructions:
#    Key Challenges : Highly imbalanced dataset
#    Techniques     : SMOTE, Undersampling, Isolation Forest
#    Models         : Logistic Regression, Random Forest, XGBoost
#    Dataset        : Credit Card Fraud Detection (Kaggle)
# ============================================================
#
#  HOW TO GET DATASET:
#  Option A (Kaggle CSV - recommended):
#    Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
#    Place "creditcard.csv" in same folder as this script
#
#  Option B (Auto-generate realistic synthetic data):
#    Script will auto-generate if CSV not found
#
#  INSTALL REQUIREMENTS (run once):
#    pip install pandas numpy matplotlib seaborn scikit-learn
#    pip install imbalanced-learn xgboost shap
# ============================================================

import warnings
warnings.filterwarnings('ignore')

import os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    accuracy_score, f1_score
)
from sklearn.pipeline import Pipeline

from imblearn.over_sampling  import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline       import Pipeline as ImbPipeline

import xgboost as xgb
import shap

print("=" * 65)
print("   MAJOR PROJECT: CREDIT CARD FRAUD DETECTION")
print("   PDF: SMOTE + Undersampling + Isolation Forest")
print("   Models: Logistic Regression, Random Forest, XGBoost")
print("=" * 65)


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 1: LOAD DATASET                                    ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n[1/8] Loading Dataset...")

def generate_synthetic_fraud_data(n=284807, fraud_rate=0.00173, seed=42):
    """Generate realistic synthetic credit card fraud data matching Kaggle structure."""
    np.random.seed(seed)
    n_fraud  = int(n * fraud_rate)
    n_normal = n - n_fraud

    # PCA-like features V1-V28 (realistic distributions)
    normal_data = np.random.randn(n_normal, 28)
    fraud_data  = np.random.randn(n_fraud, 28)

    # Fraud has shifted distributions on key features
    fraud_data[:, 0]  -= 4.5   # V1
    fraud_data[:, 1]  += 2.8   # V2
    fraud_data[:, 2]  -= 3.2   # V3
    fraud_data[:, 3]  += 2.0   # V4
    fraud_data[:, 9]  -= 2.1   # V10
    fraud_data[:, 11] -= 5.0   # V12
    fraud_data[:, 13] -= 3.5   # V14
    fraud_data[:, 15] -= 2.8   # V16

    X = np.vstack([normal_data, fraud_data])
    y = np.array([0]*n_normal + [1]*n_fraud)

    # Amount (log-normal, fraud tends to be smaller)
    amount_normal = np.random.lognormal(3.0, 1.5, n_normal)
    amount_fraud  = np.random.lognormal(2.0, 1.2, n_fraud)
    amounts = np.concatenate([amount_normal, amount_fraud])
    times   = np.random.uniform(0, 172800, n)

    cols = [f'V{i}' for i in range(1, 29)]
    df = pd.DataFrame(X, columns=cols)
    df['Amount'] = amounts
    df['Time']   = times
    df['Class']  = y

    # Shuffle
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df

# Try loading Kaggle CSV first
csv_path = 'creditcard.csv'
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print(f"  ✅ Loaded Kaggle CSV: {len(df):,} transactions")
else:
    print("  ⚠️  creditcard.csv not found — generating realistic synthetic data")
    print("      (Download from Kaggle for real results)")
    df = generate_synthetic_fraud_data()
    print(f"  ✅ Synthetic dataset: {len(df):,} transactions")

n_fraud  = df['Class'].sum()
n_normal = len(df) - n_fraud
fraud_pct = 100 * n_fraud / len(df)

print(f"\n  Total transactions : {len(df):,}")
print(f"  Normal (Class=0)   : {n_normal:,} ({100-fraud_pct:.3f}%)")
print(f"  Fraud  (Class=1)   : {n_fraud:,} ({fraud_pct:.3f}%)")
print(f"  Imbalance ratio    : {n_normal//n_fraud}:1")


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 2: DATA CLEANING & PREPROCESSING                   ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n[2/8] Data Cleaning & Preprocessing...")

# Check missing values
missing = df.isnull().sum().sum()
print(f"  Missing values : {missing}")
print(f"  Duplicates     : {df.duplicated().sum():,}")
df = df.drop_duplicates()

# Feature Engineering
# Scale Amount and Time (V1-V28 are already PCA-scaled)
scaler = StandardScaler()
df['Amount_Scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_Scaled']   = scaler.fit_transform(df[['Time']])

# Log transform of Amount
df['Log_Amount'] = np.log1p(df['Amount'])

# Hour of day from Time
df['Hour'] = (df['Time'] % 86400) // 3600

print(f"  ✅ Scaled Amount and Time")
print(f"  ✅ Added Log_Amount and Hour features")
print(f"  Dataset shape  : {df.shape}")

# Feature matrix
feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount_Scaled', 'Time_Scaled', 'Log_Amount']
X = df[feature_cols]
y = df['Class']

# Train/Test split — stratified to preserve fraud ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {len(X_train):,} | Test: {len(X_test):,}")
print(f"  Train fraud: {y_train.sum():,} | Test fraud: {y_test.sum():,}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 3: HANDLING IMBALANCED DATA                        ║
# ║  PDF requirements: SMOTE, Undersampling, Isolation Forest   ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n[3/8] Handling Imbalanced Dataset...")

# ── TECHNIQUE 1: SMOTE (Synthetic Minority Oversampling) ──────
print("\n  ── TECHNIQUE 1: SMOTE ──")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"  Before SMOTE: Fraud={y_train.sum():,} | Normal={len(y_train)-y_train.sum():,}")
print(f"  After  SMOTE: Fraud={y_train_smote.sum():,} | Normal={len(y_train_smote)-y_train_smote.sum():,}")
print(f"  New ratio: 1:1 (balanced)")

# ── TECHNIQUE 2: RANDOM UNDERSAMPLING ────────────────────────
print("\n  ── TECHNIQUE 2: Random Undersampling ──")
rus = RandomUnderSampler(random_state=42, sampling_strategy=0.5)
X_train_under, y_train_under = rus.fit_resample(X_train, y_train)
print(f"  Before: Normal={len(y_train)-y_train.sum():,} | Fraud={y_train.sum():,}")
print(f"  After : Normal={len(y_train_under)-y_train_under.sum():,} | Fraud={y_train_under.sum():,}")

# ── TECHNIQUE 3: ISOLATION FOREST (Anomaly Detection) ────────
print("\n  ── TECHNIQUE 3: Isolation Forest (Anomaly Detection) ──")
iso_forest = IsolationForest(
    n_estimators=100,
    contamination=fraud_pct/100,
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_train)
iso_pred_raw = iso_forest.predict(X_test)
iso_pred = np.where(iso_pred_raw == -1, 1, 0)  # -1=anomaly=fraud

iso_acc = accuracy_score(y_test, iso_pred)
iso_f1  = f1_score(y_test, iso_pred)
iso_scores = -iso_forest.score_samples(X_test)
iso_auc = roc_auc_score(y_test, iso_scores)

print(f"  Isolation Forest Accuracy : {iso_acc:.4f}")
print(f"  Isolation Forest F1-Score : {iso_f1:.4f}")
print(f"  Isolation Forest ROC-AUC  : {iso_auc:.4f}")
print(classification_report(y_test, iso_pred, target_names=['Normal','Fraud']))


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 4: MODEL 1 — LOGISTIC REGRESSION                   ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n[4/8] Training Models...")
results = {}

def evaluate_model(name, y_true, y_pred, y_prob):
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    auc  = roc_auc_score(y_true, y_prob)
    ap   = average_precision_score(y_true, y_prob)
    cm   = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        'accuracy': acc, 'f1': f1, 'auc': auc, 'ap': ap,
        'y_pred': y_pred, 'y_prob': y_prob,
        'cm': cm, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp
    }

# ── Logistic Regression on SMOTE data ────────────────────────
print("\n  ── MODEL 1: Logistic Regression (SMOTE) ──")
t0 = time.time()
lr = LogisticRegression(max_iter=1000, C=0.01, random_state=42, n_jobs=-1)
lr.fit(X_train_smote, y_train_smote)
lr_time = time.time() - t0
lr_pred = lr.predict(X_test)
lr_prob = lr.predict_proba(X_test)[:, 1]
results['Logistic Regression'] = evaluate_model('LR', y_test, lr_pred, lr_prob)
results['Logistic Regression']['time'] = lr_time
print(f"  Train time : {lr_time:.2f}s")
print(f"  Accuracy   : {results['Logistic Regression']['accuracy']:.4f}")
print(f"  F1-Score   : {results['Logistic Regression']['f1']:.4f}")
print(f"  ROC-AUC    : {results['Logistic Regression']['auc']:.4f}")
print(f"  Avg Prec   : {results['Logistic Regression']['ap']:.4f}")
print(classification_report(y_test, lr_pred, target_names=['Normal','Fraud']))


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 5: MODEL 2 — RANDOM FOREST                         ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n  ── MODEL 2: Random Forest (class_weight balanced) ──")
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_time = time.time() - t0
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]
results['Random Forest'] = evaluate_model('RF', y_test, rf_pred, rf_prob)
results['Random Forest']['time'] = rf_time
print(f"  Train time : {rf_time:.2f}s")
print(f"  Accuracy   : {results['Random Forest']['accuracy']:.4f}")
print(f"  F1-Score   : {results['Random Forest']['f1']:.4f}")
print(f"  ROC-AUC    : {results['Random Forest']['auc']:.4f}")
print(f"  Avg Prec   : {results['Random Forest']['ap']:.4f}")
print(classification_report(y_test, rf_pred, target_names=['Normal','Fraud']))


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 6: MODEL 3 — XGBOOST                               ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n  ── MODEL 3: XGBoost (scale_pos_weight for imbalance) ──")
scale_pos = int(n_normal / n_fraud)
print(f"  scale_pos_weight = {scale_pos} (handles imbalance)")
t0 = time.time()
xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale_pos,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric='aucpr',
    random_state=42,
    n_jobs=-1,
    verbosity=0
)
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)
xgb_time = time.time() - t0
xgb_pred = xgb_model.predict(X_test)
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
results['XGBoost'] = evaluate_model('XGB', y_test, xgb_pred, xgb_prob)
results['XGBoost']['time'] = xgb_time
print(f"  Train time : {xgb_time:.2f}s")
print(f"  Accuracy   : {results['XGBoost']['accuracy']:.4f}")
print(f"  F1-Score   : {results['XGBoost']['f1']:.4f}")
print(f"  ROC-AUC    : {results['XGBoost']['auc']:.4f}")
print(f"  Avg Prec   : {results['XGBoost']['ap']:.4f}")
print(classification_report(y_test, xgb_pred, target_names=['Normal','Fraud']))


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 7: SHAP EXPLAINABILITY                             ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n[5/8] SHAP Model Explainability (XGBoost)...")

explainer   = shap.TreeExplainer(xgb_model)
X_sample    = X_test.iloc[:500]
shap_values = explainer.shap_values(X_sample)

# SHAP Summary Plot
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_sample, show=False, max_display=15)
plt.title('SHAP Feature Importance — XGBoost', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Saved: plot_shap_summary.png")

# SHAP Bar Plot
plt.figure(figsize=(9, 6))
shap.summary_plot(shap_values, X_sample, plot_type='bar', show=False, max_display=15)
plt.title('SHAP Mean |Feature Impact| — XGBoost', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Saved: plot_shap_bar.png")


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 8: ALL VISUALIZATIONS                              ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n[6/8] Generating Visualizations...")

# ── Plot 1: Class Imbalance ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Bar chart
axes[0].bar(['Normal', 'Fraud'], [n_normal, n_fraud],
            color=['#2ecc71', '#e74c3c'], edgecolor='white', width=0.5)
for bar, v in zip(axes[0].patches, [n_normal, n_fraud]):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+500,
                 f'{v:,}', ha='center', fontsize=11, fontweight='bold')
axes[0].set_title('Class Distribution (Raw)', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Count'); axes[0].set_yscale('log')
axes[0].spines[['top','right']].set_visible(False)

# Pie chart
axes[1].pie([n_normal, n_fraud],
            labels=[f'Normal\n{n_normal:,}\n({100-fraud_pct:.2f}%)',
                    f'Fraud\n{n_fraud:,}\n({fraud_pct:.3f}%)'],
            colors=['#2ecc71','#e74c3c'], autopct='', startangle=90,
            wedgeprops={'edgecolor':'white', 'linewidth':2})
axes[1].set_title('Class Imbalance Ratio', fontsize=13, fontweight='bold')
plt.suptitle('Credit Card Fraud — Severe Class Imbalance', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('plot1_class_imbalance.png', dpi=150)
plt.close()
print("  Saved: plot1_class_imbalance.png")

# ── Plot 2: Before vs After SMOTE ────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
datasets = [
    ('Original\n(Imbalanced)', y_train, '#3498db', '#e74c3c'),
    ('After SMOTE\n(Oversampled)', y_train_smote, '#2ecc71', '#e74c3c'),
    ('After Undersampling', y_train_under, '#9b59b6', '#e74c3c'),
]
for ax, (title, y_data, c1, c2) in zip(axes, datasets):
    n0 = (y_data==0).sum(); n1 = (y_data==1).sum()
    bars = ax.bar(['Normal','Fraud'], [n0, n1], color=[c1, c2], edgecolor='white', width=0.5)
    for bar, v in zip(bars, [n0, n1]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(n0,n1)*0.01,
                f'{v:,}', ha='center', fontsize=10, fontweight='bold')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Count'); ax.spines[['top','right']].set_visible(False)
plt.suptitle('Effect of Resampling Techniques on Class Distribution',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plot2_resampling_comparison.png', dpi=150)
plt.close()
print("  Saved: plot2_resampling_comparison.png")

# ── Plot 3: Transaction Amount Distribution ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
normal_amt = df[df['Class']==0]['Amount']
fraud_amt  = df[df['Class']==1]['Amount']

axes[0].hist(normal_amt[normal_amt < 500], bins=50, color='#2ecc71',
             alpha=0.7, label='Normal', density=True)
axes[0].hist(fraud_amt[fraud_amt < 500],   bins=50, color='#e74c3c',
             alpha=0.7, label='Fraud',  density=True)
axes[0].set_title('Transaction Amount Distribution (<$500)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Amount ($)'); axes[0].set_ylabel('Density')
axes[0].legend(); axes[0].spines[['top','right']].set_visible(False)

axes[1].boxplot([normal_amt.clip(0, 500), fraud_amt.clip(0, 500)],
                labels=['Normal','Fraud'],
                patch_artist=True,
                boxprops=dict(facecolor='#3498db', alpha=0.6),
                medianprops=dict(color='red', linewidth=2))
axes[1].set_title('Amount Distribution (Boxplot, clipped $500)',
                  fontsize=12, fontweight='bold')
axes[1].set_ylabel('Amount ($)'); axes[1].spines[['top','right']].set_visible(False)
plt.suptitle('Transaction Amount: Normal vs Fraudulent',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plot3_amount_distribution.png', dpi=150)
plt.close()
print("  Saved: plot3_amount_distribution.png")

# ── Plot 4: Model Performance Comparison ─────────────────────
model_names = list(results.keys())
metrics     = ['accuracy', 'f1', 'auc', 'ap']
metric_lbls = ['Accuracy', 'F1-Score', 'ROC-AUC', 'Avg Precision']
colors      = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6']

x = np.arange(len(model_names)); w = 0.18
fig, ax = plt.subplots(figsize=(13, 6))
for i, (m, lbl, col) in enumerate(zip(metrics, metric_lbls, colors)):
    vals = [results[n][m] for n in model_names]
    bars = ax.bar(x + i*w - 1.5*w, vals, w, label=lbl, color=col, edgecolor='white')
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                f'{bar.get_height():.3f}', ha='center', fontsize=8, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylim(0.7, 1.05)
ax.set_title('Model Performance Comparison — All Metrics', fontsize=14, fontweight='bold')
ax.legend(loc='lower right'); ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('plot4_model_comparison.png', dpi=150)
plt.close()
print("  Saved: plot4_model_comparison.png")

# ── Plot 5: Confusion Matrices ────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, name in zip(axes, model_names):
    cm = results[name]['cm']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal','Fraud'],
                yticklabels=['Normal','Fraud'], ax=ax,
                annot_kws={'size': 13, 'weight': 'bold'})
    ax.set_title(f'Confusion Matrix\n{name}', fontsize=12, fontweight='bold')
    ax.set_ylabel('True'); ax.set_xlabel('Predicted')
    r = results[name]
    ax.set_xlabel(f'Predicted\nTP={r["tp"]} | FP={r["fp"]} | FN={r["fn"]}', fontsize=10)
plt.suptitle('Confusion Matrices — All Models', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plot5_confusion_matrices.png', dpi=150)
plt.close()
print("  Saved: plot5_confusion_matrices.png")

# ── Plot 6: ROC Curves ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
roc_colors = ['#3498db', '#2ecc71', '#e74c3c']
for name, col in zip(model_names, roc_colors):
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_prob'])
    auc = results[name]['auc']
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})', color=col, lw=2)

# Isolation Forest
fpr_iso, tpr_iso, _ = roc_curve(y_test, iso_scores)
ax.plot(fpr_iso, tpr_iso, label=f'Isolation Forest (AUC={iso_auc:.4f})',
        color='#9b59b6', lw=2, linestyle='--')
ax.plot([0,1],[0,1],'k--', lw=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — All Models + Isolation Forest',
             fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('plot6_roc_curves.png', dpi=150)
plt.close()
print("  Saved: plot6_roc_curves.png")

# ── Plot 7: Precision-Recall Curves ──────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
for name, col in zip(model_names, roc_colors):
    prec, rec, _ = precision_recall_curve(y_test, results[name]['y_prob'])
    ap = results[name]['ap']
    ax.plot(rec, prec, label=f'{name} (AP={ap:.4f})', color=col, lw=2)
ax.axhline(y=fraud_pct/100, color='gray', linestyle='--', lw=1,
           label=f'Baseline ({fraud_pct:.3f}%)')
ax.set_xlabel('Recall', fontsize=12); ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves — All Models', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('plot7_precision_recall.png', dpi=150)
plt.close()
print("  Saved: plot7_precision_recall.png")

# ── Plot 8: Feature Importance (Random Forest + XGBoost) ─────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# Random Forest
rf_imp = pd.Series(rf.feature_importances_, index=feature_cols).nlargest(15)
axes[0].barh(rf_imp.index, rf_imp.values, color='#2ecc71', edgecolor='white')
axes[0].set_title('Top 15 Features — Random Forest', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Importance'); axes[0].invert_yaxis()
axes[0].spines[['top','right']].set_visible(False)
# XGBoost
xgb_imp = pd.Series(xgb_model.feature_importances_, index=feature_cols).nlargest(15)
axes[1].barh(xgb_imp.index, xgb_imp.values, color='#e74c3c', edgecolor='white')
axes[1].set_title('Top 15 Features — XGBoost', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Importance'); axes[1].invert_yaxis()
axes[1].spines[['top','right']].set_visible(False)
plt.suptitle('Feature Importance Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plot8_feature_importance.png', dpi=150)
plt.close()
print("  Saved: plot8_feature_importance.png")

# ── Plot 9: Isolation Forest Anomaly Scores ───────────────────
fig, ax = plt.subplots(figsize=(9, 5))
score_normal = iso_scores[y_test == 0]
score_fraud  = iso_scores[y_test == 1]
ax.hist(score_normal, bins=60, alpha=0.6, color='#2ecc71',
        label=f'Normal (n={len(score_normal):,})', density=True)
ax.hist(score_fraud,  bins=60, alpha=0.8, color='#e74c3c',
        label=f'Fraud (n={len(score_fraud):,})',   density=True)
ax.set_xlabel('Anomaly Score', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.set_title('Isolation Forest Anomaly Score Distribution',
             fontsize=14, fontweight='bold')
ax.legend(); ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('plot9_isolation_forest_scores.png', dpi=150)
plt.close()
print("  Saved: plot9_isolation_forest_scores.png")

# ── Plot 10: Transaction Patterns by Hour ─────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
# Hour distribution
normal_hour = df[df['Class']==0]['Hour']
fraud_hour  = df[df['Class']==1]['Hour']
axes[0].hist(normal_hour, bins=24, alpha=0.6, color='#2ecc71',
             label='Normal', density=True)
axes[0].hist(fraud_hour,  bins=24, alpha=0.8, color='#e74c3c',
             label='Fraud',  density=True)
axes[0].set_title('Transactions by Hour of Day', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Hour'); axes[0].set_ylabel('Density')
axes[0].legend(); axes[0].spines[['top','right']].set_visible(False)

# Correlation heatmap of top features with Class
top_feats = xgb_imp.index[:12].tolist() + ['Class']
corr = df[top_feats].corr()
sns.heatmap(corr, cmap='RdBu_r', center=0, ax=axes[1],
            annot=False, square=True, linewidths=0.5)
axes[1].set_title('Feature Correlation with Class', fontsize=12, fontweight='bold')
plt.suptitle('Transaction Patterns & Feature Correlations',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plot10_patterns_correlation.png', dpi=150)
plt.close()
print("  Saved: plot10_patterns_correlation.png")


# ╔══════════════════════════════════════════════════════════════╗
# ║  SECTION 9: LIVE FRAUD DETECTION DEMO                       ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n[7/8] Live Fraud Detection Demo...")
print("=" * 65)

# Sample 5 real transactions from test set
fraud_idx  = np.where(y_test == 1)[0][:3]
normal_idx = np.where(y_test == 0)[0][:2]
demo_idx   = np.concatenate([fraud_idx, normal_idx])
np.random.shuffle(demo_idx)

print(f"\n  {'#':<4} {'True Label':<15} {'LR':<12} {'RF':<12} {'XGBoost':<12} {'Fraud Prob'}")
print(f"  {'-'*65}")
for i, idx in enumerate(demo_idx):
    sample     = X_test.iloc[[idx]]
    true_label = "🚨 FRAUD" if y_test.iloc[idx] == 1 else "✅ NORMAL"
    lr_p  = lr.predict_proba(sample)[0][1]
    rf_p  = rf.predict_proba(sample)[0][1]
    xgb_p = xgb_model.predict_proba(sample)[0][1]
    avg_p = (lr_p + rf_p + xgb_p) / 3
    lr_l  = "FRAUD" if lr_p > 0.5 else "NORMAL"
    rf_l  = "FRAUD" if rf_p > 0.5 else "NORMAL"
    xgb_l = "FRAUD" if xgb_p > 0.5 else "NORMAL"
    print(f"  {i+1:<4} {true_label:<15} {lr_l:<12} {rf_l:<12} {xgb_l:<12} {avg_p:.4f}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  FINAL SUMMARY                                               ║
# ╚══════════════════════════════════════════════════════════════╝

print(f"\n[8/8] Final Summary")
print("=" * 65)
print(f"  DATASET SUMMARY")
print(f"  Total transactions : {len(df):,}")
print(f"  Fraud transactions : {n_fraud:,} ({fraud_pct:.3f}%)")
print(f"  Imbalance ratio    : {n_normal//n_fraud}:1")
print()
print(f"  IMBALANCE TECHNIQUES APPLIED:")
print(f"  1. SMOTE              → Balanced to 1:1 ({y_train_smote.sum():,} synthetic fraud samples)")
print(f"  2. Undersampling      → Reduced normal to 2:1 ratio")
print(f"  3. Isolation Forest   → Anomaly detection, AUC={iso_auc:.4f}")
print()
print(f"  {'Model':<25} {'Accuracy':>10} {'F1-Score':>10} {'ROC-AUC':>10} {'Avg Prec':>10} {'Time':>8}")
print(f"  {'-'*73}")
for name, r in results.items():
    print(f"  {name:<25} {r['accuracy']:>10.4f} {r['f1']:>10.4f} {r['auc']:>10.4f} {r['ap']:>10.4f} {r['time']:>6.1f}s")

best = max(results, key=lambda n: results[n]['auc'])
print(f"\n  🏆 Best Model: {best} (ROC-AUC: {results[best]['auc']:.4f})")
print(f"\n  All 10 plots + 2 SHAP plots saved successfully!")
print("=" * 65)
