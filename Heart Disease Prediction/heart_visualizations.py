import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "Final_Visualizations"))
os.makedirs(OUT_DIR, exist_ok=True)

# 1) البحث عن ملف البيانات النظيفة المتاح
candidate_files = [
    os.path.join(BASE_DIR, "Notebook", "heart_disease_cleaned_scaled.csv"),
    os.path.join(BASE_DIR, "Notebook", "heart_disease_cleaned.csv"),
    os.path.join(BASE_DIR, "heart_disease_cleaned.csv"),
]

data_path = next((p for p in candidate_files if os.path.exists(p)), None)
if data_path is None:
    raise FileNotFoundError("لم يتم العثور على ملف heart_disease_cleaned CSV.")

print(f"[1/4] Loading dataset from: {data_path}")
df = pd.read_csv(data_path)

target_col = next((c for c in ["target_bin", "target", "num", "diagnosis"] if c in df.columns), df.columns[-1])
y = (df[target_col] > 0).astype(int).values
drop_cols = [c for c in ["target_bin", "target", "num"] if c in df.columns]
X_df = df.drop(columns=drop_cols).select_dtypes(include=[np.number]).fillna(0.0)
X = X_df.values.astype(float)

# تقسيم Train / Test بنسبة 80/20 بشكل متوازن (Stratified)
rng = np.random.default_rng(42)
idx_0 = np.where(y == 0)[0]
idx_1 = np.where(y == 1)[0]
rng.shuffle(idx_0)
rng.shuffle(idx_1)

test_0 = idx_0[: max(1, int(0.2 * len(idx_0)))]
test_1 = idx_1[: max(1, int(0.2 * len(idx_1)))]
train_0 = idx_0[len(test_0):]
train_1 = idx_1[len(test_1):]

train_idx = np.concatenate([train_0, train_1])
test_idx = np.concatenate([test_0, test_1])
rng.shuffle(train_idx)
rng.shuffle(test_idx)

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

# توحيد القياس (Standardization) على بيانات التدريب فقط
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1.0
X_train_s = (X_train - mean) / std
X_test_s = (X_test - mean) / std

def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))

def fit_logistic_regression(X_tr, y_tr, lr=0.05, epochs=1500, reg=0.01):
    n_samples, n_features = X_tr.shape
    w = np.zeros(n_features)
    b = 0.0
    for _ in range(epochs):
        probs = sigmoid(X_tr @ w + b)
        dw = (X_tr.T @ (probs - y_tr)) / n_samples + reg * w
        db = np.mean(probs - y_tr)
        w -= lr * dw
        b -= lr * db
    return w, b

def fit_weighted_centroid_model(X_tr, y_tr):
    # نموذج يعتمد على فروق المتوسطات المرجحة بالارتباط مع الهدف
    c1 = X_tr[y_tr == 1].mean(axis=0)
    c0 = X_tr[y_tr == 0].mean(axis=0)
    diff = c1 - c0
    scores_tr = X_tr @ diff
    s_min, s_max = scores_tr.min(), scores_tr.max()
    scale = (s_max - s_min) if (s_max - s_min) > 1e-8 else 1.0
    return diff, s_min, scale

def compute_roc_auc(y_true, y_score):
    thresholds = np.linspace(1.0, 0.0, 201)
    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)
    fpr_list, tpr_list = [], []
    for th in thresholds:
        pred = (y_score >= th).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        tpr_list.append(tp / P if P > 0 else 0.0)
        fpr_list.append(fp / N if N > 0 else 0.0)
    fpr = np.array(fpr_list)
    tpr = np.array(tpr_list)
    order = np.argsort(fpr)
    fpr_s, tpr_s = fpr[order], tpr[order]
    auc = float(np.trapezoid(tpr_s, fpr_s)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_s, fpr_s))
    return fpr_s, tpr_s, auc

def compute_metrics(y_true, y_pred, y_prob):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, (tp + fp))
    rec = tp / max(1, (tp + fn))
    f1 = (2 * prec * rec) / max(1e-8, (prec + rec))
    _, _, auc = compute_roc_auc(y_true, y_prob)
    return acc, prec, rec, f1, auc, np.array([[tn, fp], [fn, tp]])

print("[2/4] Training & evaluating classification models (NumPy fallback)...")
w, b = fit_logistic_regression(X_train_s, y_train)
prob_lr = sigmoid(X_test_s @ w + b)
pred_lr = (prob_lr >= 0.5).astype(int)

diff, s_min, scale = fit_weighted_centroid_model(X_train_s, y_train)
prob_wc = np.clip(((X_test_s @ diff) - s_min) / scale, 0.0, 1.0)
pred_wc = (prob_wc >= 0.5).astype(int)

# نموذج ثالث يعتمد على أعلى 3 خصائص ارتباطاً بالهدف
corrs = np.abs(np.corrcoef(X_train_s.T, y_train)[:-1, -1])
corrs = np.nan_to_num(corrs, nan=0.0)
top3_idx = np.argsort(corrs)[-3:]
w3, b3 = fit_logistic_regression(X_train_s[:, top3_idx], y_train, lr=0.08, epochs=1500, reg=0.005)
prob_t3 = sigmoid(X_test_s[:, top3_idx] @ w3 + b3)
pred_t3 = (prob_t3 >= 0.5).astype(int)

model_outputs = {
    "Logistic Regression (All Features)": (pred_lr, prob_lr),
    "Logistic Regression (Top-3 Features)": (pred_t3, prob_t3),
    "Centroid Discriminant": (pred_wc, prob_wc),
}

rows = []
cms = {}
for m_name, (y_pr, y_pb) in model_outputs.items():
    acc, prec, rec, f1, auc, cm = compute_metrics(y_test, y_pr, y_pb)
    rows.append({
        "Model": m_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ROC_AUC": auc,
    })
    cms[m_name] = cm
    print(f"  - {m_name}: Acc={acc:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}, AUC={auc:.3f}")

results_df = pd.DataFrame(rows).sort_values(by="ROC_AUC", ascending=False)
best_model = results_df.iloc[0]["Model"]
best_pred, best_prob = model_outputs[best_model]
best_cm = cms[best_model]

print(f"\n[3/4] Generating classification visualizations in: {OUT_DIR}")

# 1) Confusion Matrix لأفضل نموذج
plt.figure(figsize=(7, 5.5))
sns.heatmap(
    best_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Pred: No Disease (0)", "Pred: Disease (1)"],
    yticklabels=["Actual: No Disease (0)", "Actual: Disease (1)"],
)
plt.title(f"Confusion Matrix - {best_model}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "clf_model_01_confusion_matrix.png"), dpi=300)
plt.close()

# 2) ROC-AUC Curves
plt.figure(figsize=(8, 6))
for m_name, (_, y_pb) in model_outputs.items():
    fpr, tpr, auc_val = compute_roc_auc(y_test, y_pb)
    plt.plot(fpr, tpr, linewidth=2, label=f"{m_name} (AUC = {auc_val:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess (AUC = 0.500)")
plt.title("ROC Curves - Heart Disease Classification", fontsize=13, fontweight="bold")
plt.xlabel("False Positive Rate", fontsize=11)
plt.ylabel("True Positive Rate (Recall)", fontsize=11)
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "clf_model_02_roc_auc.png"), dpi=300)
plt.close()

# 3) Actual vs. Predicted
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

counts_df = pd.DataFrame({
    "No Disease (0)": [int(np.sum(y_test == 0)), int(np.sum(best_pred == 0))],
    "Disease (1)": [int(np.sum(y_test == 1)), int(np.sum(best_pred == 1))],
}, index=["Actual", "Predicted"])

counts_df.plot(kind="bar", ax=axes[0], color=["#3498db", "#e74c3c"])
axes[0].set_title(f"Actual vs. Predicted Counts ({best_model})", fontsize=11, fontweight="bold")
axes[0].set_ylabel("Number of Patients")
axes[0].set_xticklabels(["Actual", "Predicted"], rotation=0)
for container in axes[0].containers:
    axes[0].bar_label(container, padding=2)

actual_labels = np.where(y_test == 1, "Actual: Disease (1)", "Actual: No Disease (0)")
sns.stripplot(x=actual_labels, y=best_prob, ax=axes[1], jitter=0.15, alpha=0.8)
axes[1].axhline(0.5, linestyle="--", color="red", label="Decision Threshold (0.5)")
axes[1].set_title("Predicted Score vs. Actual Class", fontsize=11, fontweight="bold")
axes[1].set_ylabel("Predicted Probability / Score")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "clf_model_03_actual_vs_predicted.png"), dpi=300)
plt.close()

# 4) مقارنة المقاييس بين النماذج
melted = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"],
    var_name="Metric",
    value_name="Score",
)
plt.figure(figsize=(10, 5.5))
ax = sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
ax.set_ylim(0, 1.12)
plt.title("Classification Metrics Comparison Across Models", fontsize=13, fontweight="bold")
plt.ylabel("Score")
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "clf_model_04_models_comparison.png"), dpi=300)
plt.close()

print("[4/4] Done! Saved classification visualizations to:", OUT_DIR)