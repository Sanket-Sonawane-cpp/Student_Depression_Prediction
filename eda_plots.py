"""
EDA Plots – Student Depression Dataset
=======================================
Run:  python eda_plots.py
Output: one PNG per section (8 files) saved in the current directory.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.gridspec import GridSpec

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH = "student_depression_dataset.csv"   # adjust if needed
PALETTE   = {"Depressed": "#E05C5C", "Not Depressed": "#5C8DE0"}
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)

# Identify numerical and categorical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object', 'string']).columns

# Fill missing values in numerical columns using median (robust to outliers)
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing values in categorical columns using mode (most frequent value)
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Remove non-informative column (ID has no predictive value)
if "id" in df.columns:
    df = df.drop(columns=["id"])

# Drop low-variance / mostly zero columns that add noise
df = df.drop(columns=["Work Pressure", "Job Satisfaction"])

#Remove rows with invalid zero values in critical columns (CGPA, Work/Study_Hours, Study_Satisfaction)
df = df[(df["CGPA"] != 0) & (df["Work/Study Hours"] != 0)]

'''# Visualize distribution of target variable (Depression) to check for class imbalance
sns.countplot(x="Depression", data=df)
plt.title("Distribution of Depression")
plt.xlabel("Depression")
plt.ylabel("Count")
plt.show()'''

#remove rows with "Others" in Dietary Habits and Sleep Duration to focus on main categories
df = df[df["Dietary Habits"] != "Others"]
df = df[df["Sleep Duration"] != "Others"]

# Clean sleep-duration strings (strip surrounding quotes / whitespace)
df["Sleep Duration"] = df["Sleep Duration"].str.strip("' ")

# Ordinal helpers
sleep_order = ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours", "Others"]
diet_order  = ["Unhealthy", "Moderate", "Healthy", "Others"]

# Readable depression label
df["Depression Label"] = df["Depression"].map({1: "Depressed", 0: "Not Depressed"})
# Remove invalid Academic Pressure values (0 has no real meaning here)
df = df[df["Academic Pressure"] != 0]

# Remove invalid Financial Stress entries (the "?" values)
df = df[df["Financial Stress"] != "?"]

# Also ensure Financial Stress is numeric after removing bad entries
df["Financial Stress"] = pd.to_numeric(df["Financial Stress"])

df = df[df["Academic Pressure"] != 0]

# Remove invalid Financial Stress entries (the "?" values)
df = df[df["Financial Stress"] != "?"]

# Also ensure Financial Stress is numeric after removing bad entries
df["Financial Stress"] = pd.to_numeric(df["Financial Stress"])

df["High_Academic_Pressure"] = (df["Academic Pressure"] >= 4).astype(int)


# ═══════════════════════════════════════════════════════════════════════════════
#trying to create new features based on insights from EDA

df["Academic_pressure_study_satisfaction"] = df["Academic Pressure"] / df["Study Satisfaction"]


# ═══════════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════════
# 1.  TARGET-CLASS DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("1 · Target Distribution – Depression", fontsize=15, fontweight="bold", y=1.01)

counts = df["Depression Label"].value_counts()
colors = [PALETTE["Depressed"], PALETTE["Not Depressed"]]

# Pie
axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%",
            colors=colors, startangle=140,
            wedgeprops=dict(edgecolor="white", linewidth=2))
axes[0].set_title("Proportion")

# Bar
axes[1].bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
for i, v in enumerate(counts.values):
    axes[1].text(i, v + 150, f"{v:,}", ha="center", fontsize=11)
axes[1].set_ylabel("Count")
axes[1].set_title("Absolute Counts")
axes[1].tick_params(axis="x")

plt.tight_layout()
plt.savefig("01_target_distribution.png")
plt.close()
print("Saved 01_target_distribution.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 2.  NUMERIC FEATURE DISTRIBUTIONS  (histograms + KDE, split by depression)
# ═══════════════════════════════════════════════════════════════════════════════
num_cols = ["Age", "CGPA", "Academic_pressure_study_satisfaction",
            "Work/Study Hours", "Financial Stress"]

fig, axes = plt.subplots(4, 2, figsize=(14, 18))
fig.suptitle("2 · Numeric Feature Distributions by Depression Status",
             fontsize=15, fontweight="bold")
axes = axes.flatten()

for ax, col in zip(axes, num_cols):
    for label, color in PALETTE.items():
        subset = pd.to_numeric(df[df["Depression Label"] == label][col], errors="coerce").dropna()
        ax.hist(subset, bins=30, alpha=0.45, color=color, density=True, label=label)
        if subset.nunique() > 5:
            subset.plot.kde(ax=ax, color=color, linewidth=2)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("02_numeric_distributions.png")
plt.close()
print("Saved 02_numeric_distributions.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 3.  CORRELATION HEAT-MAP
# ═══════════════════════════════════════════════════════════════════════════════
corr_cols = num_cols + ["Depression"]
corr_df = df[corr_cols].apply(pd.to_numeric, errors="coerce")
corr = corr_df.corr()

fig, ax = plt.subplots(figsize=(10, 8))
fig.suptitle("3 · Pearson Correlation Matrix", fontsize=15, fontweight="bold")
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
plt.tight_layout()
plt.savefig("03_correlation_heatmap.png")
plt.close()
print("Saved 03_correlation_heatmap.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 4.  BOX-PLOTS: KEY NUMERIC FEATURES vs DEPRESSION
# ═══════════════════════════════════════════════════════════════════════════════
box_cols = ["Age", "CGPA", "Academic Pressure", "Financial Stress",
            "Work/Study Hours", "Study Satisfaction"]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("4 · Box-plots: Key Features vs Depression", fontsize=15, fontweight="bold")
axes = axes.flatten()

for ax, col in zip(axes, box_cols):
    sns.boxplot(data=df, x="Depression Label", y=col, ax=ax,
                palette=PALETTE, order=["Not Depressed", "Depressed"],
                flierprops=dict(marker="o", markersize=2, alpha=0.3))
    ax.set_title(col)
    ax.set_xlabel("")

plt.tight_layout()
plt.savefig("04_boxplots.png")
plt.close()
print("Saved 04_boxplots.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 5.  CATEGORICAL FEATURES vs DEPRESSION RATE
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 14))
fig.suptitle("5 · Depression Rate by Categorical Features", fontsize=15, fontweight="bold")
gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.4)

def dep_rate_bar(ax, col, order=None, title=None, rotate=False):
    rate = df.groupby(col)["Depression"].mean().reset_index()
    rate.columns = [col, "Depression Rate"]
    rate = rate.dropna(subset=[col, "Depression Rate"])
    rate[col] = rate[col].astype(str)
    if order:
        order_str = [str(o) for o in order]
        rate = rate[rate[col].isin(order_str)]
        rate[col] = pd.Categorical(rate[col], categories=order_str, ordered=True)
        rate = rate.sort_values(col).dropna(subset=[col])
    else:
        rate = rate.sort_values("Depression Rate", ascending=False)
    bars = ax.bar(rate[col].astype(str), rate["Depression Rate"],
                  color="#E05C5C", edgecolor="white", linewidth=1.2)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.0%}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title(title or col)
    ax.set_xlabel("")
    if rotate:
        ax.tick_params(axis="x", rotation=30)

dep_rate_bar(fig.add_subplot(gs[0, 0]), "Gender", title="Gender")
dep_rate_bar(fig.add_subplot(gs[0, 1]), "Sleep Duration", order=sleep_order,
             title="Sleep Duration", rotate=True)
dep_rate_bar(fig.add_subplot(gs[0, 2]), "Dietary Habits", order=diet_order,
             title="Dietary Habits")
dep_rate_bar(fig.add_subplot(gs[1, 0]), "Have you ever had suicidal thoughts ?",
             title="Suicidal Thoughts")
dep_rate_bar(fig.add_subplot(gs[1, 1]), "Family History of Mental Illness",
             title="Family History")

# Top-10 degrees
top_deg = df["Degree"].value_counts().head(10).index.tolist()
ax_deg = fig.add_subplot(gs[1, 2])
dep_rate_bar(ax_deg, "Degree",
             order=top_deg,
             title="Top-10 Degrees", rotate=True)

dep_rate_bar(fig.add_subplot(gs[2,0]), "High_Academic_Pressure", title="High Academic Pressure")
plt.savefig("05_categorical_depression_rate.png")
plt.close()
print("Saved 05_categorical_depression_rate.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 6.  AGE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("6 · Age Analysis", fontsize=15, fontweight="bold")

# Age histogram by depression
for label, color in PALETTE.items():
    axes[0].hist(df[df["Depression Label"] == label]["Age"],
                 bins=20, alpha=0.6, color=color, label=label, edgecolor="white")
axes[0].set_title("Age Distribution by Depression")
axes[0].set_xlabel("Age")
axes[0].legend()

# Depression rate by age bin
df["Age Bin"] = pd.cut(df["Age"], bins=[17, 21, 25, 30, 35, 60],
                        labels=["18-21", "22-25", "26-30", "31-35", "36+"])
rate_age = df.groupby("Age Bin", observed=True)["Depression"].mean()
axes[1].bar(rate_age.index.astype(str), rate_age.values,
            color="#E05C5C", edgecolor="white", linewidth=1.2)
axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
axes[1].set_title("Depression Rate by Age Group")
axes[1].set_xlabel("Age Group")

# CGPA vs Age scatter coloured by depression
for label, color in PALETTE.items():
    sub = df[df["Depression Label"] == label].sample(n=min(1500, len(df)), random_state=42)
    axes[2].scatter(sub["Age"], sub["CGPA"], c=color, alpha=0.3,
                    s=12, label=label)
axes[2].set_title("Age vs CGPA (sample, n=1500)")
axes[2].set_xlabel("Age")
axes[2].set_ylabel("CGPA")
axes[2].legend()

plt.tight_layout()
plt.savefig("06_age_analysis.png")
plt.close()
print("Saved 06_age_analysis.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 7.  PRESSURE × SATISFACTION HEAT-MAP (depression rate)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("7 · Pressure × Satisfaction: Average Depression Rate",
             fontsize=15, fontweight="bold")

for ax, (x_col, y_col, title) in zip(axes, [
    ("Academic Pressure", "Study Satisfaction", "Academic Pressure vs Study Satisfaction"),
    ("Financial Stress",  "Work/Study Hours",   "Financial Stress vs Work/Study Hours"),
]):
    pivot = df.pivot_table(values="Depression", index=y_col, columns=x_col, aggfunc="mean")
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Reds",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Depression Rate"})
    ax.set_title(title)
    ax.invert_yaxis()

plt.tight_layout()
plt.savefig("07_pressure_satisfaction_heatmap.png")
plt.close()
print("Saved 07_pressure_satisfaction_heatmap.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 8.  TOP CITIES: DEPRESSION RATE (horizontal bar)
# ═══════════════════════════════════════════════════════════════════════════════
city_stats = (
    df.groupby("City")
    .agg(Total=("Depression", "count"), Depressed=("Depression", "sum"))
    .query("Total >= 300")
    .assign(Rate=lambda d: d["Depressed"] / d["Total"])
    .sort_values("Rate", ascending=True)
    .tail(20)
)

fig, ax = plt.subplots(figsize=(10, 8))
fig.suptitle("8 · Depression Rate by City (top 20, min 300 students)",
             fontsize=14, fontweight="bold")

bars = ax.barh(city_stats.index, city_stats["Rate"],
               color="#E05C5C", edgecolor="white", linewidth=1.2)
for bar in bars:
    ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.0%}", va="center", fontsize=9)

ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set_xlabel("Depression Rate")
ax.set_xlim(0, 0.85)
ax.grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("08_city_depression_rate.png")
plt.close()
print("Saved 08_city_depression_rate.png")

print("\n✅  All 8 plots generated successfully.")
