"""
Synthetic Tax Compliance Dataset Generator
Generates ~500,000 realistic taxpayer records with fraud signals
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
random.seed(42)

N = 500_000

def generate_taxpayer_dataset(n=N):
    print(f"[1/7] Generating {n:,} taxpayer IDs and demographics...")

    # ── IDs & demographics ────────────────────────────────────────────────────
    taxpayer_ids = [f"TXP{str(i).zfill(8)}" for i in range(1, n+1)]

    taxpayer_types = np.random.choice(
        ['Individual', 'Small Business', 'Corporation', 'Partnership', 'Trust'],
        size=n, p=[0.55, 0.22, 0.12, 0.07, 0.04]
    )

    states = [
        'CA','TX','FL','NY','PA','IL','OH','GA','NC','MI',
        'NJ','VA','WA','AZ','MA','TN','IN','MD','MO','CO',
        'WI','MN','SC','AL','LA','KY','OR','OK','CT','UT'
    ]
    taxpayer_states = np.random.choice(states, size=n)

    filing_years = np.random.choice([2019, 2020, 2021, 2022, 2023], size=n,
                                    p=[0.12, 0.15, 0.22, 0.26, 0.25])

    # ── Income ────────────────────────────────────────────────────────────────
    print("[2/7] Simulating income & financial data...")

    # Base income varies by taxpayer type
    base_income_params = {
        'Individual':     (65_000,  45_000),
        'Small Business': (250_000, 180_000),
        'Corporation':    (2_500_000, 2_000_000),
        'Partnership':    (800_000,  600_000),
        'Trust':          (400_000,  350_000),
    }

    reported_income = np.zeros(n)
    actual_income   = np.zeros(n)

    for tp, (mu, sigma) in base_income_params.items():
        mask = taxpayer_types == tp
        cnt  = mask.sum()
        inc  = np.abs(np.random.normal(mu, sigma, cnt))
        reported_income[mask] = inc

    # ~8 % under-report income (fraud signal)
    under_report_mask = np.random.random(n) < 0.08
    actual_income = reported_income.copy()
    actual_income[under_report_mask] *= np.random.uniform(1.15, 2.5, under_report_mask.sum())

    # ── Deductions ────────────────────────────────────────────────────────────
    # Normal deductions: 10-30 % of income
    deduction_ratio = np.random.uniform(0.10, 0.30, n)
    deductions      = reported_income * deduction_ratio

    # ~6 % inflate deductions (fraud)
    inflate_ded_mask = np.random.random(n) < 0.06
    deductions[inflate_ded_mask] *= np.random.uniform(1.5, 4.0, inflate_ded_mask.sum())

    # ── Tax calculations ──────────────────────────────────────────────────────
    taxable_income = np.maximum(reported_income - deductions, 0)

    # Simulate progressive tax (simplified)
    def calc_tax(income_arr):
        tax = np.zeros_like(income_arr)
        tax += np.minimum(income_arr, 10_275) * 0.10
        tax += np.maximum(np.minimum(income_arr, 41_775) - 10_275, 0) * 0.12
        tax += np.maximum(np.minimum(income_arr, 89_075) - 41_775, 0) * 0.22
        tax += np.maximum(np.minimum(income_arr, 170_050) - 89_075, 0) * 0.24
        tax += np.maximum(np.minimum(income_arr, 215_950) - 170_050, 0) * 0.32
        tax += np.maximum(np.minimum(income_arr, 539_900) - 215_950, 0) * 0.35
        tax += np.maximum(income_arr - 539_900, 0) * 0.37
        return tax

    tax_liability = calc_tax(taxable_income)

    # ~5 % under-pay taxes (fraud)
    under_pay_mask = np.random.random(n) < 0.05
    tax_paid = tax_liability.copy()
    tax_paid[under_pay_mask] *= np.random.uniform(0.3, 0.85, under_pay_mask.sum())

    # ── Effective tax rates ───────────────────────────────────────────────────
    effective_tax_rate = np.where(
        reported_income > 0, tax_liability / reported_income, 0
    )

    # ── Foreign transactions ──────────────────────────────────────────────────
    print("[3/7] Adding foreign transactions & risk features...")

    has_foreign_transactions = np.random.random(n) < 0.18
    foreign_transaction_amount = np.where(
        has_foreign_transactions,
        np.abs(np.random.exponential(50_000, n)),
        0.0
    )
    # Fraudulent taxpayers have higher foreign amounts
    fraud_foreign = inflate_ded_mask | under_report_mask
    foreign_transaction_amount[fraud_foreign] *= np.random.uniform(2, 6,
                                                                    fraud_foreign.sum())

    # ── Previous audit history ────────────────────────────────────────────────
    prior_audits    = np.random.choice([0, 1, 2, 3], size=n, p=[0.78, 0.14, 0.05, 0.03])
    prior_penalties = np.random.choice([0, 1, 2],    size=n, p=[0.82, 0.13, 0.05])

    # ── Business expenses (for non-individuals) ───────────────────────────────
    business_expenses = np.where(
        taxpayer_types != 'Individual',
        np.abs(np.random.normal(reported_income * 0.4, reported_income * 0.1)),
        0.0
    )

    # ── Filing behaviour ──────────────────────────────────────────────────────
    late_filing = np.random.random(n) < 0.12
    # Fraud correlates slightly with late filing
    late_filing[fraud_foreign] |= np.random.random(fraud_foreign.sum()) < 0.25

    amended_returns = np.random.choice([0, 1, 2], size=n, p=[0.88, 0.09, 0.03])

    # ── Sector ────────────────────────────────────────────────────────────────
    sectors = [
        'Retail', 'Technology', 'Healthcare', 'Finance', 'Real Estate',
        'Manufacturing', 'Construction', 'Transportation', 'Education',
        'Hospitality', 'Agriculture', 'Energy', 'Professional Services', 'Other'
    ]
    sector_probs = [0.12,0.11,0.09,0.08,0.09,0.08,0.07,0.06,0.05,0.07,0.05,0.05,0.07,0.01]
    taxpayer_sector = np.random.choice(sectors, size=n, p=sector_probs)

    # ── Derived / engineered features ─────────────────────────────────────────
    print("[4/7] Engineering derived features...")

    deduction_to_income_ratio = np.where(
        reported_income > 0, deductions / reported_income, 0
    )
    income_variance = np.abs(actual_income - reported_income) / np.maximum(actual_income, 1)
    tax_gap         = np.maximum(tax_liability - tax_paid, 0)

    # Z-score of deductions within sector (anomaly signal)
    deduction_zscore = np.zeros(n)
    for sec in sectors:
        mask = taxpayer_sector == sec
        vals = deductions[mask]
        mu, sigma = vals.mean(), vals.std()
        if sigma > 0:
            deduction_zscore[mask] = (vals - mu) / sigma

    # Z-score of income within taxpayer type
    income_zscore = np.zeros(n)
    for tp in np.unique(taxpayer_types):
        mask = taxpayer_types == tp
        vals = reported_income[mask]
        mu, sigma = vals.mean(), vals.std()
        if sigma > 0:
            income_zscore[mask] = (vals - mu) / sigma

    # ── Composite risk score (ground-truth for supervised ML) ─────────────────
    print("[5/7] Computing ground-truth risk labels...")

    risk_score = (
        0.25 * np.clip(deduction_to_income_ratio / 0.5, 0, 1) +
        0.20 * np.clip(income_variance, 0, 1) +
        0.15 * (has_foreign_transactions.astype(float)) +
        0.10 * (prior_audits / 3.0) +
        0.10 * (prior_penalties / 2.0) +
        0.08 * (late_filing.astype(float)) +
        0.07 * np.clip(np.abs(deduction_zscore) / 5, 0, 1) +
        0.05 * (amended_returns / 2.0)
    )
    risk_score = np.clip(risk_score + np.random.normal(0, 0.05, n), 0, 1)

    # Binary audit flag (top ~15 % are flagged)
    audit_required = (risk_score > np.percentile(risk_score, 85)).astype(int)

    # ── Random dates ──────────────────────────────────────────────────────────
    print("[6/7] Adding timestamps...")

    base_dates = [datetime(y, 1, 1) for y in filing_years]
    filing_dates = [
        base_dates[i] + timedelta(days=random.randint(30, 365))
        for i in range(n)
    ]

    # ── Assemble DataFrame ────────────────────────────────────────────────────
    print("[7/7] Assembling final DataFrame...")

    df = pd.DataFrame({
        'taxpayer_id':               taxpayer_ids,
        'taxpayer_type':             taxpayer_types,
        'state':                     taxpayer_states,
        'sector':                    taxpayer_sector,
        'filing_year':               filing_years,
        'filing_date':               filing_dates,
        'late_filing':               late_filing.astype(int),
        'amended_returns':           amended_returns,
        'reported_income':           reported_income.round(2),
        'actual_income':             actual_income.round(2),
        'deductions':                deductions.round(2),
        'taxable_income':            taxable_income.round(2),
        'tax_liability':             tax_liability.round(2),
        'tax_paid':                  tax_paid.round(2),
        'tax_gap':                   tax_gap.round(2),
        'effective_tax_rate':        effective_tax_rate.round(4),
        'deduction_to_income_ratio': deduction_to_income_ratio.round(4),
        'business_expenses':         business_expenses.round(2),
        'has_foreign_transactions':  has_foreign_transactions.astype(int),
        'foreign_transaction_amount':foreign_transaction_amount.round(2),
        'income_variance':           income_variance.round(4),
        'deduction_zscore':          deduction_zscore.round(4),
        'income_zscore':             income_zscore.round(4),
        'prior_audits':              prior_audits,
        'prior_penalties':           prior_penalties,
        'risk_score':                risk_score.round(4),
        'audit_required':            audit_required,
    })

    return df


if __name__ == "__main__":
    print("=" * 55)
    print("  AI-Powered Tax Compliance — Dataset Generator")
    print("=" * 55)

    df = generate_taxpayer_dataset(N)

    out_path = "data/taxpayer_data.parquet"
    import os; os.makedirs("data", exist_ok=True)
    df.to_parquet(out_path, index=False)

    # Also save a 50K CSV sample for quick inspection
    df.sample(50_000, random_state=42).to_csv("data/taxpayer_sample_50k.csv", index=False)

    print(f"\n✅ Dataset saved → {out_path}")
    print(f"   Shape : {df.shape}")
    print(f"   Audit flag rate : {df['audit_required'].mean():.1%}")
    print(f"   Total tax gap   : ${df['tax_gap'].sum():,.0f}")
    print(f"\nColumn dtypes:\n{df.dtypes}")
