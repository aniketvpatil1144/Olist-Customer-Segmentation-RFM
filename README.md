# Olist Customer Segmentation (RFM) and Repeat-Purchase Model

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL-FFF000?logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-model-F7931E?logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/data-real%20(Olist%2C%20Kaggle)-16a34a)

Who are Olist's customers, what brings a first-time buyer back, and is it worth paying to bring them back?

This project uses **about 95,000 real customers** of Olist, a Brazilian marketplace. It builds **RFM segments** with a recommended action for each group, measures **what drives a second order**, trains a **repeat-purchase model** on a time-based split, and then costs two outreach campaigns to answer the business question: **who should we target, and what is it worth?**

**[Open the notebook →](notebooks/customer_segmentation_and_repeat_model.ipynb)**

---

## Key findings

| # | Finding |
|---|---|
| 1 | **97% of customers buy only once.** The second order is the main growth lever |
| 2 | Two one-time-buyer segments, **New high spenders** and **Big spenders at risk**, are 30% of customers but **56% of spend** |
| 3 | Only **1.6%** of first-time buyers come back in months 2 to 7 |
| 4 | An **early reorder** (within 30 days) is the strongest signal, at 5.0% vs 1.5% (3.3×). **Category** is next: fashion bags and accessories, sports and leisure, and bed and bath return most often |
| 5 | Review score and delivery speed point the right way (5★: 1.72% vs 1 to 2★: 1.28%), but the gaps are within the margin of error |
| 6 | The best model reaches a test **ROC AUC of 0.57**, a weak but real signal. The top 10% by score return **1.7×** as often as average, and the top 20% hold **30% of returners** |
| 7 | A **BRL 15 second-order voucher loses money at every cut-off**: it would have to more than double the return rate (+102%) to break even, because most vouchers go to people who would return anyway |
| 8 | A cheap **email reminder aimed at the top 20 to 40%** by score comes out slightly ahead; emailing everyone does not |

> The model is deliberately reported as it is. With first-order data alone, repeat buying on Olist is mostly unpredictable. The value is in **ranking who is worth paying to reach** and in showing that a blanket voucher would waste money. That is the same lesson as my [free-delivery A/B test](https://github.com/aniketvpatil1144/Free-Delivery-AB-Test).

## 1. RFM segments

![RFM segments](images/01_rfm_segments.png)

Recency and Monetary are scored in quintiles (5 = best). **Frequency is scored as 1, 2 or 3+ orders**, because almost everyone has exactly one order and quintiles of frequency would be meaningless. The scores roll up into 8 segments:

| Segment | Customers | Share of spend | Recommended action |
|---|---:|---:|---|
| New high spenders | 15.4% | 28.2% | Turn into a second purchase in the next 60 days: thank-you note and a related-category offer |
| Big spenders at risk | 14.7% | 27.5% | Highest-value win-back: personal message with related products; test any discount on a holdout first |
| Cooling down | 19.4% | 17.8% | Reminder plus a time-limited offer before they go quiet |
| Lost | 24.2% | 10.6% | Low-cost reactivation only (one email) |
| New customers | 23.3% | 10.3% | Onboarding journey: delivery follow-up, how-to content, related-product reminder |
| Champions | 1.1% | 2.4% | Reward and protect: early access, loyalty perks, referrals |
| Lapsed repeat buyers | 1.1% | 1.9% | Personal "we miss you" win-back |
| Loyal | 0.9% | 1.3% | Cross-sell related categories |

## 2. What brings a first-time buyer back?

![Repeat drivers](images/02_repeat_drivers.png)

**Cohort:** 49,976 customers whose first order was between Jan 2017 and Jan 2018. **Outcome:** another order 31 to 210 days later. Orders in the first 30 days are excluded from the outcome, because many are split baskets placed the same day.

**No look-ahead:** each customer is scored 30 days after their first order, using only facts known by then. A delivery or review that happened later counts as "not yet known".

## 3. Repeat-purchase model

![Model performance](images/03_model_performance.png)

| | Logistic regression | Gradient-boosted trees |
|---|---:|---:|
| 5-fold CV ROC AUC (train) | 0.56 | 0.53 |
| **Test ROC AUC** | 0.56 | **0.57** |
| Test PR AUC (base rate 1.38%) | 0.019 | 0.020 |

- **Time-based split:** train on first orders from Jan to Sep 2017, test on Oct 2017 to Jan 2018. This mirrors real use: train on the past, score new customers.
- **18 features** from the first order: value, freight share, items, sellers, instalments, payment type, voucher use, category, region, weekend and hour, delivery status and days, lateness, review score and comment, and early reorder.
- **Permutation importance:** order value, category, freight share and early reorder do most of the work.

![Feature importance](images/04_feature_importance.png)

## 4. Who to target, and what it is worth

![Targeting value](images/05_targeting_value.png)

Two channels are costed on the test cohort (about 24,000 customers). These are **scenario assumptions**, set in one cell of the notebook so they can be changed:

| | A. Email / app reminder | B. BRL 15 voucher |
|---|---|---|
| Cost | BRL 0.05 per customer contacted | BRL 15 per voucher used, including by people who would have returned anyway |
| Assumed effect | +10% relative chance of returning | +20% relative chance of returning |
| Margin on an extra order | 20% of BRL 148 = about BRL 30 | same |
| **Result** | Slightly positive for the top 20 to 40%, negative for everyone | **Negative at every cut-off**; break-even needs more than +102% uplift |

The real uplift is unknown, so the next step is a **holdout test** in the top deciles before scaling anything. The notebook also writes a [scored target list](results/target_list_top20pct.csv) (priority A: top 10%, B: next 10%) for a CRM team.

## Recommendations

1. Make the **second order** the main growth KPI.
2. **Don't fund blanket second-order vouchers**: the subsidy mostly pays customers who would come back anyway.
3. Use **cheap channels aimed with the score**, and confirm the uplift with a holdout test.
4. **Fix the first experience** (delivery and seller quality). The effect on repeat buying here is small, but it matters a lot for reviews: late orders average about 2.3★.
5. Use **RFM for messaging** and **the score for budget**.
6. Before chasing a better model, add better inputs: browsing, cart and email-engagement data, which this public data does not have.

## How it is built

| File | What it does |
|---|---|
| [`sql/01_customer_orders.sql`](sql/01_customer_orders.sql) | DuckDB: one row per valid order with the real customer, value, category, payment, delivery and latest review |
| [`sql/02_rfm_segments.sql`](sql/02_rfm_segments.sql) | RFM scores (`ntile`, with a deterministic tiebreaker) and segment rules |
| [`sql/03_model_features.sql`](sql/03_model_features.sql) | Cohort, 30-day score date, features known by then, and the 31 to 210 day target |
| [`notebooks/…ipynb`](notebooks/customer_segmentation_and_repeat_model.ipynb) | Segments, drivers with 95% Wilson intervals, models, deciles, campaign costing |
| [`scripts/build_notebook.py`](scripts/build_notebook.py) | Builds the notebook from code, so it is reproducible and easy to review |
| [`scripts/get_data.py`](scripts/get_data.py) | Downloads the raw data and checks SHA-256 hashes |
| [`results/`](results) | Segment summary, driver tables, model scores, deciles, targeting plan, target list |

The same RFM logic also runs as a tested dbt model (`mart_customer_rfm`) in my [Olist dbt + DuckDB pipeline](https://github.com/aniketvpatil1144/Olist-dbt-DuckDB-Pipeline).

## Run it yourself

```bash
git clone https://github.com/aniketvpatil1144/Olist-Customer-Segmentation-RFM.git
cd Olist-Customer-Segmentation-RFM
pip install -r requirements.txt
python scripts/get_data.py            # downloads the 8 Olist CSVs into data/raw
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/customer_segmentation_and_repeat_model.ipynb
```

Every run gives identical results: rows are ordered explicitly and all random seeds are fixed.

## Skills shown

Customer segmentation (RFM) · cohort design without look-ahead leakage · SQL in DuckDB (CTEs, window functions, `arg_max`, `ntile`) · confidence intervals · scikit-learn pipelines · time-based validation · imbalanced-class metrics (ROC AUC, PR AUC, lift, gain) · permutation importance · campaign economics and break-even analysis · honest reporting of a weak model

## Related projects

[Olist SQL case study](https://github.com/aniketvpatil1144/Olist-Ecommerce-SQL-Case-Study) · [Olist dbt pipeline](https://github.com/aniketvpatil1144/Olist-dbt-DuckDB-Pipeline) · [Free-delivery A/B test](https://github.com/aniketvpatil1144/Free-Delivery-AB-Test) · [Portfolio](https://aniketvpatil1144.github.io/)

## Data and licence

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle), **CC BY-NC-SA 4.0**. The data is real and anonymised, and is used here for non-commercial learning. Campaign values are scenarios built on the stated assumptions, not measured results.

---

Built by **Aniket Patil**, Senior Data Analyst · [LinkedIn](https://www.linkedin.com/in/aniket-v-patil) · [GitHub](https://github.com/aniketvpatil1144)
