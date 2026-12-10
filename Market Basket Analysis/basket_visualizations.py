import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
from apriori_rules import load_basket

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "Final_Visualizations"))
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# تحميل البيانات من كود العضو رقم 6 وتوحيد InvoiceNo لتجنب DtypeWarning
basket = load_basket()
basket.index = basket.index.astype(str)
basket_bool = basket > 0

frequent_itemsets = apriori(basket_bool, min_support=0.02, use_colnames=True)
frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)
frequent_itemsets = frequent_itemsets.sort_values(by="support", ascending=False)

rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
rules = rules.sort_values(by=["lift", "confidence"], ascending=[False, False])

# 1) أعلى 10 منتجات من حيث Support
single_items = frequent_itemsets[frequent_itemsets["length"] == 1].head(10).copy()
single_items["item_name"] = single_items["itemsets"].apply(lambda s: next(iter(s)))
single_items["support_pct"] = single_items["support"] * 100

plt.figure(figsize=(10, 6))
ax1 = sns.barplot(data=single_items, x="support_pct", y="item_name", palette="viridis")
plt.title("Top 10 Items by Support (%)", fontsize=14, fontweight="bold")
plt.xlabel("Support (%)", fontsize=12)
plt.ylabel("Item", fontsize=12)
for container in ax1.containers:
    ax1.bar_label(container, fmt="%.2f%%", padding=3, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "01_top10_support.png"), dpi=300)
plt.close()

# 2) Scatter Plot: Support vs Confidence مع تلوين وحجم حسب Lift
plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    x=rules["support"],
    y=rules["confidence"],
    c=rules["lift"],
    s=rules["lift"] * 12,
    cmap="plasma",
    alpha=0.75,
    edgecolors="black",
    linewidth=0.4,
)
plt.colorbar(scatter, label="Lift")
plt.title("Association Rules: Support vs. Confidence (Colored & Sized by Lift)", fontsize=13, fontweight="bold")
plt.xlabel("Support", fontsize=12)
plt.ylabel("Confidence", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "02_support_confidence_lift_scatter.png"), dpi=300)
plt.close()

# 3) Heatmap لأقوى 15 قاعدة حسب Lift
def fmt_set(item_set):
    return "\n".join(sorted(list(item_set)))

top_rules = rules.head(15).copy()
top_rules["antecedent_str"] = top_rules["antecedents"].apply(fmt_set)
top_rules["consequent_str"] = top_rules["consequents"].apply(fmt_set)

pivot_lift = top_rules.pivot_table(
    index="antecedent_str",
    columns="consequent_str",
    values="lift",
    aggfunc="max",
)

plt.figure(figsize=(12, 7))
sns.heatmap(pivot_lift, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5, cbar_kws={"label": "Lift"})
plt.title("Top Association Rules Heatmap by Lift", fontsize=14, fontweight="bold")
plt.xlabel("Consequents", fontsize=12)
plt.ylabel("Antecedents", fontsize=12)
plt.xticks(rotation=30, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "03_top_rules_lift_heatmap.png"), dpi=300)
plt.close()

print("Saved visualizations to:", OUT_DIR)