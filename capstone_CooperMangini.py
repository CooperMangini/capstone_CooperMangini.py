"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Cooper Mangini
Date:   12/13/2026

Business Questions:
  1. Which loan category (industry) drove the most lending volume, and was
     that consistent across all four regions?
  2. Which region has the highest average loan size, and what is driving it:
     more loans or bigger loans?
  3. Did lending volume grow or decline quarter over quarter? Which quarter
     had the steepest change?

AI Disclosure: I used Claude (Anthropic) to help write the analysis and
chart code for my three business questions, review my cleaning steps, and
word the Finding comments from the numbers my script printed. I inspected
the data, made and documented the cleaning decisions, and ran all code on
my own dataset.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

# Paths are built from this file's location, so the script runs from any
# folder on a fresh download of the repo (no hardcoded paths).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "capstone_finance.csv")
CLEAN_FILE = os.path.join(BASE_DIR, "data", "clean_data.csv")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")

# GitHub does not store empty folders, so create charts/ if it is missing
os.makedirs(CHARTS_DIR, exist_ok=True)

pd.set_option("display.max_columns", None)  # show every column when printing
sns.set_theme(style="whitegrid")


# Dollar labels for chart axes, e.g. 1500000 -> $1.50M, 85000 -> $85K
def dollars(x, _pos=None):
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"${x / 1_000:.0f}K"
    return f"${x:.0f}"


# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe().T)
print("Exact duplicate rows:", df.duplicated().sum())

# ── DATA QUALITY ISSUES OBSERVED (before cleaning) ────────────
# Raw shape: 5000 rows, 11 columns
#
# 1. Column names: Most have spaces and capital letters (Loan ID,
#    Application Date, Loan Amount, Interest Rate, Term Months,
#    Credit Score, Loan Status). These will be standardized to
#    lowercase with underscores so they are easier to reference in code.
#
# 2. Dates: Application Date is stored as text (str), not as a date,
#    and has 30 blank values. Most dates use the format 2025-08-21,
#    but my sample of 20 included one written as "March 15 2025".
#    Since this was only a sample, other odd entries may exist.
#
# 3. Money stored as text: Loan Amount and Profit are both str because
#    they contain "$" and commas (example: "$56,500.00"). They must be
#    converted to numbers before any math.
#
# 4. Negative amounts: Profit has negative values written like
#    "-$84,596.43". Negative profit is money lost on loans that were
#    not repaid: after cleaning, exactly 512 loans have negative profit
#    and exactly 512 loans have Default status.
#    Loan Amount has 0 negative values.
#
# 5. Category typos: The column is Industry. value_counts() shows
#    8 real categories (Retail, Professional Services, Restaurants,
#    Technology, Construction, Healthcare, Transportation, Agriculture)
#    but 44 labels because of:
#      - wrong capitals (retail, RETAIL, HEALTHCARE, ...)
#      - extra leading/trailing spaces (" Restaurants", " Construction")
#      - two misspellings: "Resturants" (41 rows) and "constrction" (24)
#    Region and Loan Status have no typos.
#
# 6. Blank cells: Region (text) has 128 blanks; Credit Score (number)
#    has 91 blanks. Application Date also has 30 blanks (see item 2).
#
# 7. Duplicate rows: 40 exact duplicate rows.
#
# 8. Impossible values: Employees has a max of 9999, while the 75th
#    percentile is only 23, so 9999 looks like a placeholder, not a
#    real company size. Employees also has a min of 0, which I will
#    look at more closely. Other columns look reasonable: Credit Score
#    520-830, Interest Rate 6.0-17.5, Term Months 12-84.

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.
rows_raw = len(df)

# Standardize column names
# Reason: lowercase names with underscores are easier to type in code
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
# Reason: a loan entered twice would be counted twice in every total
df = df.drop_duplicates()
print("Duplicate rows removed:", rows_raw - len(df))

# Parse application_date; bad entries become NaT
# Reason: dates arrive in mixed formats ("March 15 2025"), so
# format="mixed" is needed, and errors="coerce" turns junk into NaT
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)

# Drop rows with no usable date
# Reason: a loan cannot be placed in time without an application date,
# and Question 3 is measured by quarter
rows_before_dates = len(df)
df = df.dropna(subset=["application_date"])
print("Rows dropped for missing/unparseable date:", rows_before_dates - len(df))

# Convert money text to numbers: strip "$" and ","
# Reason: "$56,500.00" is text and cannot be added or averaged.
# Negative profits like "-$84,596.43" become -84596.43 and are KEPT
# Reason: negative profit is money the bank lost on a defaulted loan.
# The 512 negative-profit loans match the 512 Default loans exactly, so
# these are real losses, not errors, and they belong in the analysis
for col in ["loan_amount", "profit"]:
    df[col] = (
        df[col].str.strip()
               .str.replace("$", "", regex=False)
               .str.replace(",", "", regex=False)
               .astype(float)
    )
print("Loans with negative profit (losses):", (df["profit"] < 0).sum())

# Fix industry typos: case and spaces first, then the misspellings
# Reason: "retail", " Retail" and "RETAIL" would be counted as 3 groups
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Fill blanks
# Reason: dropping rows with a blank region would throw away valid loans,
# so label them "Unknown"; the median keeps credit_score's average stable
df["region"] = df["region"].fillna("Unknown")
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Remove impossible values
# Reason: 9999 employees is a placeholder, not a real small business
rows_before_emp = len(df)
df = df[df["employees"] != 9999].copy()
print("Rows dropped for 9999 employees:", rows_before_emp - len(df))

# Employees = 0 is kept
# Reason: a sole proprietor with no paid staff is a real small business,
# so 0 is possible, unlike 9999
print("Loans to businesses with 0 employees (kept):", (df["employees"] == 0).sum())

df = df.reset_index(drop=True)

# Verify the cleaning worked
print("\nRaw rows:", rows_raw, "| Clean rows:", len(df))
print("Blank cells left:", df.isnull().sum().sum(), "(should be 0)")
print("Industries:", df["industry"].nunique(), "(should be 8)")
print("Duplicate Loan IDs:", df["loan_id"].duplicated().sum(), "(should be 0)")
print(df.dtypes)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
# Year + quarter label (e.g. 2025Q1) for Question 3, so the chart reads
# clearly and different years would never be combined
df["year_quarter"] = df["application_date"].dt.to_period("Q")

# Loans with a known region, for the regional comparisons in Q1 and Q2
# Reason: "Unknown" is not a real region, so it is left out of the
# region-by-region comparisons but kept in all portfolio-wide totals
known_region = df[df["region"] != "Unknown"]
print("\nLoans with Unknown region (excluded from regional comparisons):",
      (df["region"] == "Unknown").sum())

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe().T)
print("\nLoans by status:")
print(df["loan_status"].value_counts())
print("\nTotal profit by industry:")
print(df.groupby("industry")["profit"].sum().sort_values(ascending=False))
total_lent = df["loan_amount"].sum()
print(f"\nTotal lent: ${total_lent:,.2f} across {len(df)} loans")
print("Date range:", df["application_date"].min().date(),
      "to", df["application_date"].max().date())

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: Which loan category (industry) drove the most lending volume,
# and was that consistent across all four regions?
industry_volume = df.groupby("industry")["loan_amount"].sum().sort_values(ascending=False)
industry_share = industry_volume / total_lent * 100
top_ind = industry_volume.index[0]
second_ind = industry_volume.index[1]
print("\nLending volume by industry:")
print(pd.DataFrame({"dollars_lent": industry_volume.round(0),
                    "share_%": industry_share.round(1)}))

# Lending by region and industry, then the top industry in each region
region_industry = known_region.pivot_table(
    index="region", columns="industry", values="loan_amount", aggfunc="sum"
)
top_by_region = region_industry.idxmax(axis=1)
print("\nTop industry by lending volume in each region:")
print(top_by_region)

# Profit for the top industry, as context for the recommendation
top_ind_profit = df.loc[df["industry"] == top_ind, "profit"].sum()

print(f"\nQ1 FINDING: {top_ind} drove ${industry_volume.iloc[0]:,.0f} in loans, "
      f"{industry_share.iloc[0]:.1f}% of all dollars lent, vs. "
      f"{industry_share.iloc[1]:.1f}% for {second_ind}.")
if (top_by_region == top_ind).all():
    print(f"It was the top industry in all {len(top_by_region)} regions.")
else:
    others = top_by_region[top_by_region != top_ind]
    print(f"It was the top industry in {(top_by_region == top_ind).sum()} of "
          f"{len(top_by_region)} regions; "
          + ", ".join(f"{r} was led by {i}" for r, i in others.items()) + ".")
sign = "-" if top_ind_profit < 0 else ""
print(f"Total profit on {top_ind} loans: {sign}${abs(top_ind_profit):,.0f}.")

# Chart: grouped bars, dollars lent by industry within each region
plot_q1 = region_industry.reset_index().melt(
    id_vars="region", var_name="industry", value_name="dollars_lent"
)
plt.figure(figsize=(12, 6))
sns.barplot(data=plot_q1, x="region", y="dollars_lent", hue="industry")
plt.title("Dollars Lent by Industry in Each Region")
plt.xlabel("Region")
plt.ylabel("Total loan amount (USD)")
plt.gca().yaxis.set_major_formatter(FuncFormatter(dollars))
# Legend outside the plot so it doesn't cover any bars
plt.legend(title="Industry", loc="upper left", bbox_to_anchor=(1.01, 1))
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "q1_lending_by_industry_and_region.png"),
            dpi=150, bbox_inches="tight")  # BEFORE show()
plt.show()
plt.close()

# Finding: Retail drove $82,083,500 in loans, 16.5% of all dollars lent,
# vs. 14.3% for Professional Services, but it led in only 2 of 4 regions
# (North and South Florida; Central Florida was led by Restaurants and
# Tampa Bay by Professional Services), and Retail loans lost $793,065 in
# total profit.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Which region has the highest average loan size, and what is
# driving it: more loans or bigger loans?
region_summary = known_region.groupby("region").agg(
    num_loans=("loan_id", "count"),
    total_lent=("loan_amount", "sum"),
    avg_loan=("loan_amount", "mean"),
    median_loan=("loan_amount", "median"),
).sort_values("avg_loan", ascending=False)
print("\nRegion summary:")
print(region_summary.round(0))

top_region = region_summary.index[0]
top = region_summary.iloc[0]
portfolio_avg = known_region["loan_amount"].mean()
count_rank = int(region_summary["num_loans"].rank(ascending=False, method="min")[top_region])
gap = (top["avg_loan"] / portfolio_avg - 1) * 100

print(f"\nQ2 FINDING: {top_region} has the highest average loan size at "
      f"${top['avg_loan']:,.0f}, {gap:.1f}% above the average of "
      f"${portfolio_avg:,.0f} across the four regions "
      f"(median ${top['median_loan']:,.0f}).")
print(f"It ranks #{count_rank} of {len(region_summary)} regions in number of loans "
      f"({int(top['num_loans'])} loans).")
if count_rank == 1:
    print("So it leads on both loan count and loan size.")
else:
    print("So its lead comes from bigger loans, not more loans.")

# Chart: average loan size next to number of loans, same region order
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.barplot(x=region_summary.index, y=region_summary["avg_loan"],
            ax=axes[0], color="steelblue")
axes[0].set_title("Average Loan Size by Region")
axes[0].set_xlabel("Region")
axes[0].set_ylabel("Average loan amount (USD)")
axes[0].yaxis.set_major_formatter(FuncFormatter(dollars))
sns.barplot(x=region_summary.index, y=region_summary["num_loans"],
            ax=axes[1], color="gray")
axes[1].set_title("Number of Loans by Region")
axes[1].set_xlabel("Region")
axes[1].set_ylabel("Number of loans")
for ax in axes:
    ax.tick_params(axis="x", rotation=15)
fig.suptitle("Is the Top Region Winning on Loan Size or Loan Count?")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "q2_avg_loan_vs_count_by_region.png"),
            dpi=150, bbox_inches="tight")  # BEFORE show()
plt.show()
plt.close()

# Finding: South Florida has the highest average loan at $103,605, only
# 1.6% above the four-region average of $101,996, and it ranks #2 in loan
# count (1,396 loans), so its edge comes from slightly bigger loans, not
# more loans. Average loan size barely varies by region ($99,100 to
# $103,605); the real regional difference is loan count, where North
# Florida has 722 loans, about half of Tampa Bay's 1,407.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Did lending volume grow or decline quarter over quarter?
# Which quarter had the steepest change?
quarterly = df.groupby("year_quarter")["loan_amount"].sum().sort_index()
qoq = quarterly.pct_change() * 100
print("\nQuarterly lending and quarter-over-quarter change:")
print(pd.DataFrame({"dollars_lent": quarterly.round(0), "qoq_change_%": qoq.round(1)}))

steepest_q = qoq.abs().idxmax()
steepest_val = qoq[steepest_q]
prev_q = quarterly.index[quarterly.index.get_loc(steepest_q) - 1]
overall_change = (quarterly.iloc[-1] / quarterly.iloc[0] - 1) * 100

print(f"\nQ3 FINDING: Quarterly lending {'grew' if overall_change > 0 else 'declined'} "
      f"{abs(overall_change):.1f}% from {quarterly.index[0]} (${quarterly.iloc[0]:,.0f}) "
      f"to {quarterly.index[-1]} (${quarterly.iloc[-1]:,.0f}), rising in "
      f"{(qoq > 0).sum()} quarters and falling in {(qoq < 0).sum()}.")
print(f"The steepest change was {steepest_q}: {'up' if steepest_val > 0 else 'down'} "
      f"{abs(steepest_val):.1f}% from {prev_q} "
      f"(${quarterly[prev_q]:,.0f} to ${quarterly[steepest_q]:,.0f}).")

# Chart: quarterly lending line, each point labeled with its QoQ change
labels = quarterly.index.astype(str)
plt.figure(figsize=(9, 5))
plt.plot(labels, quarterly.values, marker="o", color="steelblue")
for i in range(1, len(quarterly)):
    plt.annotate(f"{qoq.iloc[i]:+.1f}%", (labels[i], quarterly.iloc[i]),
                 textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10)
plt.title("Quarterly Lending Volume with Quarter-over-Quarter Change (2025)")
plt.xlabel("Quarter the loan application was made")
plt.ylabel("Total loan amount (USD)")
plt.gca().yaxis.set_major_formatter(FuncFormatter(dollars))
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "q3_quarterly_lending_trend.png"),
            dpi=150, bbox_inches="tight")  # BEFORE show()
plt.show()
plt.close()

# Finding: Quarterly lending declined in every quarter of 2025, falling
# 21.4% from $138,362,500 in 2025Q1 to $108,742,000 in 2025Q4, and the
# steepest drop was 2025Q4, down 10.4% from 2025Q3 ($121,424,500).

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(CLEAN_FILE, index=False)
print("\nCapstone complete. Clean data saved to", CLEAN_FILE)
