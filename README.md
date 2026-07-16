# Credit Risk Segmentation

An end-to-end customer segmentation project for credit risk analysis, combining an unsupervised ML pipeline (KMeans clustering) with an interactive Streamlit dashboard for live cohort tracking.

## Overview

This project segments a credit card customer base into behavioral cohorts using clustering over key financial features- credit score, income, debt-to-income ratio, utilization, payment behavior, and default history. The resulting segments power a dashboard that replaces manual spreadsheet-based segment review with a live, filterable, visual tool.

**Cohorts identified:**
- **High-Value, Low-Risk**- strong credit profiles, high spend, low delinquency risk
- **Premium Transactors**- high spenders who pay off balances reliably
- **Revolvers / High-Risk**- carry balances, higher utilization, elevated default risk
- **Low-Engagement / Dormant**- minimal activity, low utilization and spend

## Project Structure

```
Credit-Risk-Segmentation/
├── app.py                              # Streamlit dashboard
├── credit_risk_segmentation (2).ipynb  # EDA, feature engineering, and KMeans clustering pipeline
├── cluster_profile.csv                 # Aggregated cohort-level statistics
├── customer_segments.csv               # Customer-level data with assigned cohorts + PCA coordinates
├── requirements.txt                    # Python dependencies
└── README.md
```

## Dashboard Features

- **Top-line metrics**- total accounts, high-value cohort's share of spend, high-risk account count, average portfolio utilization
- **Cohort profile comparison**- bar chart across utilization, payment-to-spend ratio, and monthly spend
- **Spend distribution**- donut chart showing each cohort's share of aggregate spend
- **2D PCA projection**- visualizes cluster separation across the customer base
- **Customer lookup**- searchable, filterable table of individual customers by ID and cohort

## Methodology

1. **Feature engineering**- 3-month behavioral features derived from credit score, income, debt-to-income ratio, utilization, and default history
2. **Clustering**- KMeans applied over standardized features to assign each customer to a cohort
3. **Dimensionality reduction**- PCA used to project customers into 2D space for visualization
4. **Profiling**- per-cohort aggregates (average utilization, spend, payment ratio, share of total spend) computed for the dashboard

Full analysis, feature selection, and clustering steps are in `credit_risk_segmentation (2).ipynb`.

## Getting Started

### Prerequisites
- Python 3.9+

### Installation

```bash
git clone https://github.com/Nishita6/Credit-Risk-Segmentation-.git
cd Credit-Risk-Segmentation-
pip install -r requirements.txt
```

### Run the dashboard

```bash
streamlit run app.py
```
## Data

- `cluster_profile.csv`- one row per cohort, with aggregate metrics (`n_customers`, `pct_of_customers`, `pct_of_total_spend`, `avg_utilization`, `avg_pay_ratio`, `avg_monthly_spend`)
- `customer_segments.csv`- one row per customer, with `customer_id`, assigned `cohort_name`, behavioral averages, PCA coordinates (`PC1`, `PC2`), and raw features (`CreditScore`, `Income`, `DebtToIncomeRatio`, `DefaultHistory`)

## Tech Stack

- **Python**- pandas, numpy for data processing
- **scikit-learn**- KMeans clustering, PCA
- **Streamlit**- interactive dashboard
- **Plotly**- charts and visualizations
