"""Build notebooks/customer_segmentation_and_repeat_model.ipynb from the cells below.

Run from the repository root:
    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/customer_segmentation_and_repeat_model.ipynb
"""
import pathlib

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parent.parent
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# Olist customers: RFM segments and a repeat-purchase model

**Questions**
1. Who are our customers, by recency, frequency and spend (RFM), and what should we do with each group?
2. What makes a first-time buyer come back?
3. Can we predict, 30 days after a first order, who will buy again in the next 6 months, and is it worth targeting them?

**Data:** about 100,000 real orders from Olist, a Brazilian marketplace (Kaggle, CC BY-NC-SA 4.0). All SQL runs in DuckDB on the raw CSVs, using the files in `sql/`.

**Author:** Aniket Patil
""")

code("""
import pathlib, warnings
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
IMG, RES = ROOT / "images", ROOT / "results"
IMG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

BLUE, GREY, GREEN, RED, AMBER = "#2563eb", "#94a3b8", "#16a34a", "#dc2626", "#f59e0b"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10})
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

con = duckdb.connect()
import os; os.chdir(ROOT)   # the SQL files read data/raw/... relative to the repo root
for name in ["01_customer_orders", "02_rfm_segments", "03_model_features"]:
    con.execute((ROOT / "sql" / f"{name}.sql").read_text())

orders = con.execute("select * from customer_orders").df()
rfm = con.execute("select * from rfm").df()
model_data = con.execute("select * from model_data").df()
print(f"valid orders: {len(orders):,} | customers: {orders.customer_unique_id.nunique():,} | "
      f"GMV: BRL {orders.order_value.sum():,.0f}")
print(f"customers who ever ordered twice: {(rfm.orders >= 2).mean():.1%}")
""")

md("""
## 1. RFM segments

Each customer gets three scores at the snapshot date (the day after the last order in the data):

| Score | How it is measured |
|---|---|
| **R**ecency | days since the last order, in quintiles (5 = most recent) |
| **F**requency | 1, 2 or 3+ orders. About 97% of customers buy once, so quintiles would not work |
| **M**onetary | total spend, in quintiles (5 = highest) |

The scores are combined into 8 named segments (see `sql/02_rfm_segments.sql`).
""")

code("""
seg = (rfm.groupby("segment")
          .agg(customers=("customer_unique_id", "count"), avg_recency_days=("recency_days", "mean"),
               avg_orders=("orders", "mean"), avg_spend=("monetary", "mean"), total_spend=("monetary", "sum"))
          .sort_values("total_spend", ascending=False))
seg["pct_customers"] = seg.customers / seg.customers.sum()
seg["pct_value"] = seg.total_spend / seg.total_spend.sum()

actions = {
    "Champions": "Reward and protect: early access, loyalty perks. Ask for reviews and referrals",
    "Loyal": "Cross-sell related categories. Small loyalty rewards",
    "Lapsed repeat buyers": "Win back: they bought twice before, so a personal 'we miss you' offer",
    "New high spenders": "Turn into a second purchase in the next 60 days: thank-you note and a related-category offer",
    "New customers": "Onboarding journey: delivery follow-up, how-to content, related-product reminder",
    "Cooling down": "Reminder plus a time-limited offer before they go quiet",
    "Big spenders at risk": "Highest-value win-back: personal message with related products; test any discount on a holdout first",
    "Lost": "Low-cost reactivation only (one email). Do not spend much",
}
seg["recommended_action"] = seg.index.map(actions)
seg.round(3).to_csv(RES / "rfm_segment_summary.csv")
seg[["customers", "pct_customers", "pct_value", "avg_recency_days", "avg_orders", "avg_spend", "recommended_action"]]
""")

code("""
fig, ax = plt.subplots(figsize=(10, 4.6))
order = seg.sort_values("pct_value").index
y = np.arange(len(order))
ax.barh(y - 0.2, seg.loc[order, "pct_customers"], height=0.38, color=GREY, label="share of customers")
ax.barh(y + 0.2, seg.loc[order, "pct_value"], height=0.38, color=BLUE, label="share of total spend")
for i, s in enumerate(order):
    ax.text(seg.loc[s, "pct_value"] + 0.004, i + 0.2, f"{seg.loc[s, 'pct_value']:.0%}", va="center", fontsize=9, color=BLUE)
    ax.text(seg.loc[s, "pct_customers"] + 0.004, i - 0.2, f"{seg.loc[s, 'pct_customers']:.0%}", va="center", fontsize=9, color="#475569")
ax.set_yticks(y, order); ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_title("RFM segments: who our customers are and where the money comes from")
ax.legend(loc="lower right", frameon=False)
plt.tight_layout(); plt.savefig(IMG / "01_rfm_segments.png", bbox_inches="tight"); plt.show()
""")

code("""
top2 = seg.loc[["New high spenders", "Big spenders at risk"]]
repeaters = seg.loc[["Champions", "Loyal", "Lapsed repeat buyers"]]
print(f"New high spenders + Big spenders at risk: {top2.pct_customers.sum():.0%} of customers, {top2.pct_value.sum():.0%} of spend")
print(f"All repeat buyers (3 segments): {repeaters.pct_customers.sum():.1%} of customers, {repeaters.pct_value.sum():.1%} of spend")
""")

md("""
**Reading the chart:** spend is concentrated in high-value one-time buyers. Two segments, *New high spenders* and *Big spenders at risk*, hold about 30% of customers but over half of all spend. Repeat buyers are only about 3% of customers. So for Olist, **getting the second order** is the main growth lever.
""")

md("""
## 2. What makes a first-time buyer come back?

**Cohort:** customers whose first order was between Jan 2017 and Jan 2018 (about 50,000 people).
**Outcome:** another order **31 to 210 days** after the first one (roughly months 2 to 7).
Orders in the first 30 days are left out of the outcome: many are split baskets placed the same day, not real loyalty.

Only facts known **30 days after the first order** are used. A delivery or review that came later counts as "not yet known", so nothing from the future leaks in.
""")

code("""
REGION = {**dict.fromkeys(["SP", "RJ", "MG", "ES"], "Southeast"), **dict.fromkeys(["PR", "SC", "RS"], "South"),
          **dict.fromkeys(["DF", "GO", "MT", "MS"], "Central-West"),
          **dict.fromkeys(["AC", "AP", "AM", "PA", "RO", "RR", "TO"], "North"),
          **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Northeast")}
md_ = model_data.copy()
md_["region"] = md_.state.map(REGION)
base_rate = md_.target_repeat.mean()
print(f"cohort: {len(md_):,} customers | came back in days 31-210: {md_.target_repeat.sum():,} ({base_rate:.2%})")
print(f"average value of those return orders: BRL {md_.loc[md_.target_repeat, 'repeat_value'].mean():,.0f}")


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def rate_table(col, labels=None, min_n=500):
    t = md_.groupby(col, dropna=False).target_repeat.agg(["sum", "count"]).rename(columns={"sum": "repeaters", "count": "customers"})
    t = t[t.customers >= min_n]
    t["repeat_rate"] = t.repeaters / t.customers
    t[["ci_low", "ci_high"]] = [wilson(k, n) for k, n in zip(t.repeaters, t.customers)]
    if labels:
        t.index = [labels.get(i, i) for i in t.index]
    return t
""")

code("""
md_["review_group"] = md_.review_score.map({1: "1-2★", 2: "1-2★", 3: "3★", 4: "4★", 5: "5★"}).fillna("no review yet")
for c in ["delivered_by_score_date", "late_by_score_date", "reordered_within_30d", "review_has_comment",
          "used_voucher", "weekend_purchase", "target_repeat"]:
    md_[c] = md_[c].fillna(False).astype(bool)
md_["days_to_deliver"] = md_.days_to_deliver.astype(float)
delivered, late = md_.delivered_by_score_date.to_numpy(), md_.late_by_score_date.to_numpy()
md_["delivery_group"] = np.select(
    [~delivered & late, ~delivered, late, (md_.days_to_deliver.fillna(99) <= 7).to_numpy()],
    ["not delivered, late", "not delivered yet", "delivered late", "delivered in ≤7 days"], "delivered in 8-30 days")
md_["value_group"] = pd.cut(md_.order_value, [0, 50, 100, 200, 500, 1e9],
                            labels=["< 50", "50-100", "100-200", "200-500", "500+"])
md_["early_reorder"] = md_.reordered_within_30d.map({True: "yes", False: "no"})

drivers = {
    "Reordered in first 30 days": rate_table("early_reorder", min_n=300),
    "Review of first order": rate_table("review_group").reindex(["1-2★", "3★", "4★", "5★", "no review yet"]),
    "Delivery of first order": rate_table("delivery_group", min_n=300),
    "First order value (BRL)": rate_table("value_group"),
    "Customer region": rate_table("region"),
}
cat = rate_table("main_category", min_n=1000).sort_values("repeat_rate", ascending=False)

fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
for ax, (title, t) in zip(axes.flat, list(drivers.items()) + [("First order category (1,000+ buyers)", cat.head(8))]):
    t = t.dropna(subset=["repeat_rate"])
    # blue only where the whole 95% interval sits above the average, so colour means a real difference
    colors = [BLUE if lo > base_rate else (RED if hi < base_rate else GREY) for lo, hi in zip(t.ci_low, t.ci_high)]
    ax.barh(range(len(t)), t.repeat_rate, color=colors,
            xerr=[t.repeat_rate - t.ci_low, t.ci_high - t.repeat_rate], error_kw={"ecolor": "#334155", "lw": 0.8, "capsize": 2})
    ax.set_yticks(range(len(t)), [str(i).replace("_", " ") for i in t.index], fontsize=9)
    ax.invert_yaxis(); ax.axvline(base_rate, color=RED, ls="--", lw=1)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1)); ax.set_title(title, fontsize=11)
    for i, (r, hi, n) in enumerate(zip(t.repeat_rate, t.ci_high, t.customers)):
        ax.text(hi + 0.0008, i, f"{r:.1%}  (n={n:,})", va="center", fontsize=8)
    ax.set_xlim(0, max(t.ci_high.max(), base_rate) * 1.75)
fig.suptitle(f"Repeat rate (2nd order in days 31-210) by first-order facts · dashed line = average {base_rate:.2%}\\n"
             "lines show 95% confidence intervals · blue = clearly above average, red = clearly below, grey = not clearly different",
             fontweight="bold", fontsize=12)
plt.tight_layout(); plt.savefig(IMG / "02_repeat_drivers.png", bbox_inches="tight"); plt.show()
pd.concat({k: v[["customers", "repeaters", "repeat_rate", "ci_low", "ci_high"]] for k, v in drivers.items()}).round(4).to_csv(RES / "repeat_drivers.csv")
cat.round(4).to_csv(RES / "repeat_rate_by_category.csv")
""")

code("""
d = drivers
er = d["Reordered in first 30 days"]
print(f"Reordered in first 30 days: {er.loc['yes','repeat_rate']:.1%} vs {er.loc['no','repeat_rate']:.1%} "
      f"({er.loc['yes','repeat_rate']/er.loc['no','repeat_rate']:.1f}x)")
rv = d["Review of first order"]
print(f"5★ first order: {rv.loc['5★','repeat_rate']:.2%} vs 1-2★: {rv.loc['1-2★','repeat_rate']:.2%}")
print("Top categories:", ", ".join(f"{i} {r:.1%}" for i, r in cat.repeat_rate.head(4).items()))
print("Bottom categories:", ", ".join(f"{i} {r:.1%}" for i, r in cat.repeat_rate.tail(3).items()))
""")

md("""
**What the data says**
- An **early second order** is the strongest single signal. Customers who reorder within 30 days come back in months 2 to 7 at **5.0%**, against 1.5% for everyone else (3.3×).
- **The first experience points the same way, but weakly.** 5★ first orders return at 1.72%, against 1.28% for 1 to 2★. Orders still not delivered after 30 days return at about 1.1%, against 1.75% for orders delivered within a week. These gaps sit within or at the edge of the margin of error, so they are hints, not proof.
- **Category matters most after early reordering.** Fashion bags and accessories, sports and leisure, and bed and bath bring people back clearly more often than average (2.0 to 2.6%). Toys, auto and "cool stuff" bring them back least (about 1%).
- Order value and region make little difference once the confidence intervals are taken into account.

Every factor on its own moves the repeat rate by well under one percentage point. The next question is whether **combining** them can pick out the likely returners.
""")

md("""
## 3. Repeat-purchase model

**Setup**
- **Train:** first orders Jan to Sep 2017. **Test:** first orders Oct 2017 to Jan 2018. The split is by time, the way the model would really be used: trained on the past, scored on new customers.
- **Features:** 18 facts about the first order known by day 30 (value, freight share, items, sellers, instalments, payment type, voucher, category, region, weekend and hour, delivery status and days, lateness, review score and comment, early reorder).
- **Models:** logistic regression (simple and explainable) against gradient-boosted trees (`HistGradientBoostingClassifier`).
- **Metrics:** ROC AUC (0.5 = random) and PR AUC compared with the base rate, because positives are only about 1.6% of customers.
""")

code("""
top_cats = md_.main_category.value_counts().head(15).index
X = pd.DataFrame({
    "log_order_value": np.log1p(md_.order_value),
    "freight_share": md_.freight_share.fillna(0),
    "item_count": md_.item_count.clip(upper=5),
    "seller_count": md_.seller_count.clip(upper=3),
    "installments": md_.installments.fillna(1).clip(upper=12),
    "used_voucher": md_.used_voucher.astype(int),
    "weekend_purchase": md_.weekend_purchase.astype(int),
    "purchase_hour": md_.purchase_hour,
    "delivered_by_day30": md_.delivered_by_score_date.astype(int),
    "days_to_deliver": md_.days_to_deliver.fillna(md_.days_to_deliver.median()),
    "late_by_day30": md_.late_by_score_date.astype(int),
    "review_score": md_.review_score.fillna(0),
    "has_review": md_.review_score.notna().astype(int),
    "review_has_comment": md_.review_has_comment.astype(int),
    "reordered_within_30d": md_.reordered_within_30d.astype(int),
    "category": md_.main_category.where(md_.main_category.isin(top_cats), "other"),
    "payment_type": md_.payment_type.fillna("unknown"),
    "region": md_.region.fillna("unknown"),
})
y = md_.target_repeat.astype(int).values
is_train = (md_.cohort_month < pd.Timestamp("2017-10-01")).values
numeric = [c for c in X.columns if c not in ("category", "payment_type", "region")]
categorical = ["category", "payment_type", "region"]
print(f"features: {X.shape[1]} | train: {is_train.sum():,} customers ({y[is_train].mean():.2%} repeat) | "
      f"test: {(~is_train).sum():,} ({y[~is_train].mean():.2%} repeat)")

prep = ColumnTransformer([("num", StandardScaler(), numeric),
                          ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
models = {
    "Logistic regression": Pipeline([("prep", prep), ("clf", LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"))]),
    "Gradient-boosted trees": Pipeline([("prep", ColumnTransformer([("num", "passthrough", numeric),
                                         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)])),
                                        ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250,
                                                                               min_samples_leaf=200, l2_regularization=1.0,
                                                                               random_state=42))]),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, m in models.items():
    cv_auc = cross_val_score(m, X[is_train], y[is_train], cv=cv, scoring="roc_auc")
    m.fit(X[is_train], y[is_train])
    p = m.predict_proba(X[~is_train])[:, 1]
    rows.append({"model": name, "cv_auc_train (mean ± sd)": f"{cv_auc.mean():.3f} ± {cv_auc.std():.3f}",
                 "test_roc_auc": roc_auc_score(y[~is_train], p), "test_pr_auc": average_precision_score(y[~is_train], p),
                 "base_rate": y[~is_train].mean()})
scores = pd.DataFrame(rows).set_index("model")
scores.to_csv(RES / "model_scores.csv")
scores
""")

code("""
best_name = scores.test_roc_auc.idxmax()
best = models[best_name]
p_test = best.predict_proba(X[~is_train])[:, 1]
y_test = y[~is_train]
test = md_.loc[~is_train, ["customer_unique_id", "repeat_value"]].assign(score=p_test, repeat=y_test)
test["decile"] = pd.qcut(test.score.rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
dec = (test.groupby("decile").agg(customers=("repeat", "size"), repeaters=("repeat", "sum"),
                                  repeat_value=("repeat_value", "sum"), avg_score=("score", "mean")))
dec["repeat_rate"] = dec.repeaters / dec.customers
dec["lift"] = dec.repeat_rate / y_test.mean()
dec["cum_share_of_repeaters"] = dec.repeaters.cumsum() / dec.repeaters.sum()
dec["cum_share_of_customers"] = dec.customers.cumsum() / dec.customers.sum()
dec.round(4).to_csv(RES / "test_deciles.csv")
print(f"best model on the test set: {best_name}")
dec[["customers", "repeaters", "repeat_rate", "lift", "cum_share_of_repeaters"]]
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
for name, m in models.items():
    fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X[~is_train])[:, 1])
    ax.plot(fpr, tpr, lw=2, color=BLUE if name == best_name else AMBER,
            label=f"{name} (AUC {roc_auc_score(y_test, m.predict_proba(X[~is_train])[:, 1]):.2f})")
ax.plot([0, 1], [0, 1], ls="--", color=GREY, label="random (AUC 0.50)")
ax.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curve on unseen customers")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")

ax = axes[1]
ax.bar(dec.index, dec.repeat_rate, color=[BLUE if l >= 1 else GREY for l in dec.lift])
ax.axhline(y_test.mean(), color=RED, ls="--", lw=1)
ax.text(10.4, y_test.mean(), f" average\\n {y_test.mean():.2%}", color=RED, va="center", fontsize=8.5)
for i, (r, l) in enumerate(zip(dec.repeat_rate, dec.lift), start=1):
    ax.text(i, r + 0.0008, f"{l:.1f}x", ha="center", fontsize=8.5)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
ax.set(xticks=range(1, 11), xlabel="score decile (1 = highest predicted chance)", title="Actual repeat rate by score decile")

ax = axes[2]
ax.plot([0] + list(dec.cum_share_of_customers), [0] + list(dec.cum_share_of_repeaters), marker="o", color=BLUE, lw=2, label="model")
ax.plot([0, 1], [0, 1], ls="--", color=GREY, label="random targeting")
k20 = dec.cum_share_of_repeaters.iloc[1]
ax.annotate(f"top 20% of customers\\n→ {k20:.0%} of returners", xy=(0.2, k20), xytext=(0.42, k20 - 0.12),
            arrowprops={"arrowstyle": "->", "color": "#334155"}, fontsize=9)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0)); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set(xlabel="share of customers targeted", ylabel="share of returners reached", title="Gain chart")
ax.legend(frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig(IMG / "03_model_performance.png", bbox_inches="tight"); plt.show()
""")

code("""
# What the model relies on: permutation importance on the test set (drop in ROC AUC when a feature is shuffled)
from sklearn.inspection import permutation_importance
imp = permutation_importance(best, X[~is_train], y_test, scoring="roc_auc", n_repeats=10, random_state=42)
importance = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
importance.round(4).to_csv(RES / "feature_importance.csv", header=["auc_drop"])

fig, ax = plt.subplots(figsize=(8, 4.4))
top = importance.head(10)[::-1]
ax.barh(top.index.str.replace("_", " "), top.values, color=BLUE)
ax.set(xlabel="drop in test ROC AUC when the feature is shuffled", title=f"What the model uses most ({best_name.lower()})")
plt.tight_layout(); plt.savefig(IMG / "04_feature_importance.png", bbox_inches="tight"); plt.show()
importance.head(10)
""")

md("""
## 4. Who to target, and what it is worth

**The honest headline:** a test AUC of about **0.57** is a weak signal. Repeat buying on Olist is rare and mostly cannot be predicted from one order. The ranking still has some value: the top 10% of customers return about **1.7×** as often as average, and the top 20% hold about 30% of all returners. Whether that is worth anything depends on what the outreach costs, so the test cohort (Oct 2017 to Jan 2018, about 24,000 customers) is costed under two channels.

| Channel | Cost | Assumed effect (needs an A/B test) |
|---|---|---|
| **A. Email / app reminder** with related products | BRL 0.05 per customer contacted | +10% relative chance of returning |
| **B. BRL 15 voucher** for a second order | BRL 15 per voucher **used**, including by people who would have come back anyway | +20% relative chance of returning |

The marketplace is assumed to earn **20%** of each extra order's value. All of these are scenario inputs; change them in the next cell.
""")

code("""
MARGIN = 0.20
CHANNELS = {"A. Email reminder": {"cost_per_contact": 0.05, "cost_per_redemption": 0.0, "uplift": 0.10},
            "B. BRL 15 voucher": {"cost_per_contact": 0.0, "cost_per_redemption": 15.0, "uplift": 0.20}}
avg_return_value = test.loc[test.repeat == 1, "repeat_value"].mean()
print(f"average value of a return order: BRL {avg_return_value:,.0f} -> margin per extra order: BRL {avg_return_value * MARGIN:,.1f}")

plans = []
for channel, c in CHANNELS.items():
    for k in range(1, 11):
        t = test[test.decile <= k]
        n, returners = len(t), t.repeat.sum()
        extra = returners * c["uplift"]
        gain = extra * avg_return_value * MARGIN
        cost = n * c["cost_per_contact"] + (returners + extra) * c["cost_per_redemption"]
        plans.append({"channel": channel, "target": f"top {k * 10}%", "customers": n, "returners_anyway": returners,
                      "repeat_rate": returners / n, "extra_orders": extra, "extra_margin_brl": gain,
                      "cost_brl": cost, "net_brl": gain - cost})
plan = pd.DataFrame(plans)
plan.round(3).to_csv(RES / "targeting_plan.csv", index=False)
plan.pivot(index="target", columns="channel", values="net_brl").reindex([f"top {k}0%" for k in range(1, 11)]).round(0)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
labels = [f"top {k}0%" for k in range(1, 11)]
for ax, (channel, g) in zip(axes, plan.groupby("channel", sort=False)):
    g = g.set_index("target").reindex(labels)
    ax.bar(range(10), g.net_brl, color=[GREEN if v > 0 else RED for v in g.net_brl])
    ax.axhline(0, color="#334155", lw=0.8)
    span = g.net_brl.abs().max()
    for i, v in enumerate(g.net_brl):
        ax.text(i, v + (0.03 * span if v >= 0 else -0.03 * span), f"{v:,.0f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_xticks(range(10), [l.replace("top ", "") for l in labels], fontsize=8.5)
    ax.set(xlabel="customers targeted (top % by model score)", ylabel="net value (BRL)", title=channel)
    ax.set_ylim(min(0, g.net_brl.min()) - 0.12 * span, max(0, g.net_brl.max()) + 0.12 * span)
fig.suptitle("Is a second-order campaign worth it? Net value for the Oct 2017 to Jan 2018 cohort (scenario assumptions)",
             fontweight="bold", fontsize=12)
plt.tight_layout(); plt.savefig(IMG / "05_targeting_value.png", bbox_inches="tight"); plt.show()

email = plan[plan.channel.str.startswith("A")].set_index("target")
voucher = plan[plan.channel.str.startswith("B")].set_index("target")
best_k = email.net_brl.idxmax()
print(f"Email: best cut-off {best_k}, net BRL {email.loc[best_k, 'net_brl']:,.0f}; emailing everyone: BRL {email.loc['top 100%', 'net_brl']:,.0f}")
print(f"Voucher: net BRL {voucher.net_brl.max():,.0f} at best; it loses money at every cut-off")
# break-even uplift for the voucher: extra*m = (R+extra)*15  ->  u*m = (1+u)*15  ->  u = 15/(m-15)
m = avg_return_value * MARGIN
print(f"Voucher break-even: it must lift the return rate by more than {15 / (m - 15):.0%}" if m > 15 else
      f"Voucher can never break even: the margin per order (BRL {m:,.1f}) is below the voucher value (BRL 15)")
""")

code("""
# Scored list for the CRM team: the top 20% of the test cohort, with the score and the main reasons
scored = md_.loc[~is_train, ["customer_unique_id", "first_order_at", "state", "main_category", "order_value",
                             "review_score", "reordered_within_30d"]].assign(repeat_score=p_test)
scored["priority"] = pd.qcut(scored.repeat_score.rank(method="first", ascending=False), [0, .1, .2, 1],
                             labels=["A (top 10%)", "B (next 10%)", "C (rest)"])
scored.sort_values("repeat_score", ascending=False).query("priority != 'C (rest)'").round({"repeat_score": 4, "order_value": 2}).to_csv(
    RES / "target_list_top20pct.csv", index=False)
scored.priority.value_counts().sort_index()
""")

md("""
## 5. Recommendations

1. **Make the second order the main growth KPI.** About 97% of Olist customers buy once, and the two biggest-value segments are one-time buyers.
2. **Don't fund blanket second-order vouchers.** Most of the money goes to customers who would have come back anyway. With about BRL 30 of margin on a typical return order, a BRL 15 voucher loses money at every cut-off unless it more than doubles the return rate. This is the same lesson as my free-delivery A/B test: a subsidy can lift orders and still cut profit.
3. **Use cheap channels, aimed with the score.** An email or app reminder to the **top 20 to 40%** by score comes out slightly ahead under the assumptions above, while emailing everyone loses money. The score's real job is to keep spend away from people who are very unlikely to return. Confirm the uplift with a holdout test before scaling.
4. **Fix the first experience, because it is the part Olist controls.** Fast delivery and good reviews go with slightly higher return rates here, and they matter far more for reviews and reputation (late orders average about 2.3★). The delivery and seller marts in my dbt project show where to start: Northeast states and *At risk* sellers.
5. **Use RFM for messaging and the score for budget.** RFM says *what* to tell each group; the score says *who* is worth paying to reach.
6. **Get better inputs before chasing a better model.** First-order data alone gives an AUC of about 0.57. Browsing, cart and email-engagement data, which this public dataset does not have, are what usually make repeat models work.

---
*Data: Brazilian E-Commerce Public Dataset by Olist (Kaggle), CC BY-NC-SA 4.0. Campaign values are scenarios built on the stated assumptions, not measured results.*
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "customer_segmentation_and_repeat_model.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
