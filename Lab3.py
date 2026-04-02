import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from itertools import combinations
 
# 2. LOAD AND PREPARE DATA
print("=" * 65)
print("LAB 3 - ONE-WAY ANOVA: Renewable Energy Share by World Region")
print("=" * 65)
 
# Map selected representative countries to geographic regions
region_map = {
    "United States":  "North America",
    "Canada":         "North America",
    "Mexico":         "North America",
    "Brazil":         "South America",
    "Argentina":      "South America",
    "Colombia":       "South America",
    "Germany":        "Europe",
    "France":         "Europe",
    "United Kingdom": "Europe",
    "Norway":         "Europe",
    "Spain":          "Europe",
    "Russia":         "Europe",
    "China":          "Asia",
    "India":          "Asia",
    "Japan":          "Asia",
    "South Korea":    "Asia",
    "Indonesia":      "Asia",
    "Australia":      "Oceania",
    "New Zealand":    "Oceania",
    "South Africa":   "Africa",
    "Nigeria":        "Africa",
    "Egypt":          "Africa",
    "Saudi Arabia":   "Middle East",
    "Iran":           "Middle East",
    "Turkey":         "Middle East",
}
 
df = pd.read_csv("WorldEnergy.csv")
 
# Filter to known countries, years 2000-2022, non-null dependent variable
df_f = df[
    df["country"].isin(region_map.keys()) & df["year"].between(2000, 2022)
].copy()
df_f["region"] = df_f["country"].map(region_map)
df_f = df_f.dropna(subset=["renewables_share_energy"])
 
print(f"\nObservations after filtering : {len(df_f)}")
print(f"Countries                    : {df_f['country'].nunique()}")
print(f"Regions                      : {df_f['region'].nunique()}")
print(f"Year range                   : {df_f['year'].min()} - {df_f['year'].max()}")
 
# 3. DESCRIPTIVE STATISTICS
print("\n--- Descriptive Statistics: Renewables Share (%) by Region ---")
desc = (
    df_f.groupby("region")["renewables_share_energy"]
    .agg(N="count", Mean="mean", SD="std",
         Min="min", Median="median", Max="max")
    .round(3)
)
print(desc.to_string())
 
# 4. ASSUMPTION CHECKS
groups = {
    r: df_f.loc[df_f["region"] == r, "renewables_share_energy"].values
    for r in sorted(df_f["region"].unique())
}
 
# 4a. Normality - Shapiro-Wilk
print("\n--- Assumption 2: Normality (Shapiro-Wilk, per group) ---")
print(f"  {'Region':<16} {'W':>10} {'p-value':>10} {'Normal?':>10}")
print("  " + "-" * 48)
for r, data in groups.items():
    w, p = stats.shapiro(data)
    print(f"  {r:<16} {w:>10.4f} {p:>10.4f} {'Yes' if p > 0.05 else 'No':>10}")
 
# 4b. Homogeneity of variance - Levene
print("\n--- Assumption 3: Homogeneity of Variance (Levene's Test) ---")
lev_stat, lev_p = stats.levene(*groups.values())
print(f"  Levene F = {lev_stat:.4f},  p = {lev_p:.4f}")
print("  " + ("Equal variances assumed (p > 0.05)."
               if lev_p > 0.05 else
               "Unequal variances (p <= 0.05). Welch's F also reported."))
 
# 5. ONE-WAY ANOVA
print("\n--- One-Way ANOVA ---")
group_arrays = list(groups.values())
F, p_anova = stats.f_oneway(*group_arrays)
k = len(group_arrays)
N = sum(len(g) for g in group_arrays)
df_b = k - 1
df_w = N - k
 
grand_mean = df_f["renewables_share_energy"].mean()
SS_b  = sum(len(v) * (np.mean(v) - grand_mean) ** 2 for v in group_arrays)
SS_w  = sum(np.sum((v - np.mean(v)) ** 2) for v in group_arrays)
SS_t  = SS_b + SS_w
MS_b  = SS_b / df_b
MS_w  = SS_w / df_w
eta2  = SS_b / SS_t
 
print(f"\n  Source      SS          df    MS         F        p-value")
print("  " + "-" * 60)
print(f"  Between  {SS_b:>10.2f}  {df_b:>4}  {MS_b:>9.2f}  {F:>7.4f}  {p_anova:.6f}")
print(f"  Within   {SS_w:>10.2f}  {df_w:>4}  {MS_w:>9.2f}")
print(f"  Total    {SS_t:>10.2f}  {N-1:>4}")
print(f"\n  Effect size: eta^2 = {eta2:.4f}  "
      f"({'small' if eta2 < 0.06 else 'medium' if eta2 < 0.14 else 'large'})")
 
alpha = 0.05
print(f"\n  Decision (alpha = {alpha}):")
if p_anova < alpha:
    print("  REJECT H0 - Significant regional difference in renewable energy share.")
else:
    print("  FAIL TO REJECT H0 - No significant difference detected.")
 
# Welch's ANOVA (robust to unequal variances)
print("\n--- Welch's ANOVA (variance-robust) ---")
ni = np.array([len(g) for g in group_arrays])
mi = np.array([np.mean(g) for g in group_arrays])
vi = np.array([np.var(g, ddof=1) for g in group_arrays])
wi = ni / vi
W  = wi.sum()
xw = np.sum(wi * mi) / W
Lam = np.sum(((1 - wi / W) ** 2) / (ni - 1)) / (k ** 2 - 1)
F_w = np.sum(wi * (mi - xw) ** 2) / ((k - 1) * (1 + 2 * (k - 2) * Lam))
df2_w = 1 / (3 * Lam)
p_w   = 1 - stats.f.cdf(F_w, k - 1, df2_w)
print(f"  F_Welch = {F_w:.4f},  df1 = {k-1},  df2 = {df2_w:.2f},  p = {p_w:.6f}")
 
# 6. POST-HOC: PAIRWISE t-TESTS WITH BONFERRONI CORRECTION
print("\n--- Post-Hoc: Pairwise t-tests with Bonferroni Correction ---")
region_names = sorted(groups.keys())
pairs = list(combinations(region_names, 2))
m = len(pairs)
bonf_alpha = alpha / m
print(f"  Comparisons: {m},  Bonferroni alpha: {bonf_alpha:.5f}\n")
 
rows = []
for g1, g2 in pairs:
    t, p_raw = stats.ttest_ind(groups[g1], groups[g2], equal_var=False)
    p_adj = min(p_raw * m, 1.0)
    diff  = np.mean(groups[g1]) - np.mean(groups[g2])
    rows.append({
        "Group 1": g1,
        "Group 2": g2,
        "Mean Diff": round(diff, 3),
        "t-stat":    round(t, 4),
        "p (raw)":   round(p_raw, 5),
        "p (Bonf)":  round(p_adj, 5),
        "Sig?": "Yes *" if p_adj < alpha else "No",
    })
 
posthoc = pd.DataFrame(rows)
print(posthoc.to_string(index=False))
 
# 7. VISUALISATIONS
palette = "Set2"
order = desc.sort_values("Mean", ascending=False).index.tolist()
 
# Figure 1 - ANOVA diagnostic plots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(
    f"Renewable Energy Share (%) by World Region (2000-2022)\n"
    f"One-Way ANOVA  F({df_b},{df_w}) = {F:.2f},  p = {p_anova:.4f},  "
    f"eta^2 = {eta2:.3f}",
    fontsize=12, fontweight="bold"
)
 
sns.boxplot(data=df_f, x="region", y="renewables_share_energy",
            order=order, palette=palette, ax=axes[0])
axes[0].set_title("Box Plot")
axes[0].set_xlabel("Region"); axes[0].set_ylabel("Renewables Share (%)")
axes[0].tick_params(axis="x", rotation=35)
 
sns.violinplot(data=df_f, x="region", y="renewables_share_energy",
               order=order, palette=palette, inner="quartile", ax=axes[1])
axes[1].set_title("Violin Plot")
axes[1].set_xlabel("Region"); axes[1].set_ylabel("")
axes[1].tick_params(axis="x", rotation=35)
 
means  = desc.loc[order, "Mean"].values
stds   = desc.loc[order, "SD"].values
colors = sns.color_palette(palette, len(order))
bars   = axes[2].bar(order, means, yerr=stds, capsize=5,
                     color=colors, edgecolor="grey", alpha=0.85)
axes[2].set_title("Mean +/- 1 SD")
axes[2].set_xlabel("Region"); axes[2].set_ylabel("")
axes[2].tick_params(axis="x", rotation=35)
for bar, m_val, s_val in zip(bars, means, stds):
    axes[2].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + s_val + 0.3,
                 f"{m_val:.1f}%", ha="center", va="bottom", fontsize=8)
 
plt.tight_layout()
plt.savefig("Lab3_ANOVA_plots.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nFigure 1 saved -> Lab3_ANOVA_plots.png")
 
# Figure 2 - Trend over time
fig2, ax2 = plt.subplots(figsize=(12, 6))
for region in order:
    ts = (
        df_f[df_f["region"] == region]
        .groupby("year")["renewables_share_energy"].mean()
    )
    ax2.plot(ts.index, ts.values, marker="o", markersize=3, label=region)
ax2.set_title("Mean Renewable Energy Share by Region Over Time (2000-2022)",
              fontsize=13)
ax2.set_xlabel("Year"); ax2.set_ylabel("Renewables Share (%)")
ax2.legend(loc="upper left", fontsize=9); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Lab3_Trend_plot.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure 2 saved -> Lab3_Trend_plot.png")
 
print("\n" + "=" * 65)
print("Analysis complete.")
print("=" * 65)
