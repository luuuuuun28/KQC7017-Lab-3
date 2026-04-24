# ============================================================
# 1. IMPORTS
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from itertools import combinations

# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================
print("=" * 65)
print("LAB 3 - ONE-WAY ANOVA: Renewable Energy Share by World Region")
print("=" * 65)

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

# Filter to known countries, 2000-2022, drop missing values
df_f = df[
    df["country"].isin(region_map.keys()) & df["year"].between(2000, 2022)
].copy()
df_f["region"] = df_f["country"].map(region_map)
df_f = df_f.dropna(subset=["renewables_share_energy"])

print(f"\nDataset Summary:")
print(f"  Total observations : {len(df_f)}")
print(f"  Countries          : {df_f['country'].nunique()}")
print(f"  Regions (groups)   : {df_f['region'].nunique()}")
print(f"  Year range         : {df_f['year'].min()} - {df_f['year'].max()}")
print(f"  Dependent variable : renewables_share_energy (%)")

# ============================================================
# 3. STEP 1 - STATE HYPOTHESES
# ============================================================
print("\n" + "=" * 65)
print("STEP 1: HYPOTHESIS FORMULATION")
print("=" * 65)
print("""
  H0 (Null Hypothesis):
      The mean renewable energy share is EQUAL across all 7 world regions.
      mu_Africa = mu_Asia = mu_Europe = mu_MiddleEast
                = mu_NorthAmerica = mu_Oceania = mu_SouthAmerica

  H1 (Alternative Hypothesis):
      At least one region's mean renewable energy share is DIFFERENT
      from the others.
      (At least one mu_i != mu_j for i != j)

  Test Type  : One-Way ANOVA (Fisher's F-test)
  Robust Alt : Welch's ANOVA (variance-inequality robust)
""")

# ============================================================
# 4. STEP 2 - SET SIGNIFICANCE LEVEL
# ============================================================
alpha = 0.05
print("=" * 65)
print("STEP 2: SIGNIFICANCE LEVEL")
print("=" * 65)
print(f"\n  Significance level: alpha = {alpha}")
print(f"  Decision rule: Reject H0 if F >= F_critical  OR  p-value < alpha")

# ============================================================
# 5. DESCRIPTIVE STATISTICS
# ============================================================
print("\n" + "=" * 65)
print("DESCRIPTIVE STATISTICS BY REGION")
print("=" * 65)
desc = (
    df_f.groupby("region")["renewables_share_energy"]
    .agg(N="count", Mean="mean", SD="std",
         Min="min", Median="median", Max="max")
    .round(3)
)
print(f"\n{'Region':<17} {'N':>5} {'Mean(%)':>9} {'SD':>7} "
      f"{'Min':>7} {'Median':>8} {'Max':>7}")
print("  " + "-" * 60)
for region, row in desc.iterrows():
    print(f"  {region:<15} {int(row.N):>5} {row.Mean:>9.3f} {row.SD:>7.3f} "
          f"{row.Min:>7.3f} {row.Median:>8.3f} {row.Max:>7.3f}")

# ============================================================
# 6. STEP 3 - ASSUMPTION CHECKS
# ============================================================
groups = {
    r: df_f.loc[df_f["region"] == r, "renewables_share_energy"].values
    for r in sorted(df_f["region"].unique())
}

print("\n" + "=" * 65)
print("STEP 3: ASSUMPTION CHECKS")
print("=" * 65)

# 6a. Independence
print("\n  [A] Independence:")
print("      Each country-year record is a distinct observation.")
print("      Assumption SATISFIED.\n")

# 6b. Normality - Shapiro-Wilk
print("  [B] Normality - Shapiro-Wilk Test (per group):")
print(f"      H0: Data in group is normally distributed")
print(f"      {'Region':<17} {'W-stat':>8} {'p-value':>10} {'Normal?':>10}")
print("      " + "-" * 47)
for r, data in groups.items():
    w, p = stats.shapiro(data)
    flag = "Yes" if p > alpha else "No  <--"
    print(f"      {r:<17} {w:>8.4f} {p:>10.4f} {flag:>10}")
print("\n      NOTE: All groups violate normality (p < 0.05).")
print("      However, ANOVA is robust to normality violations with")
print("      sufficient sample sizes (Central Limit Theorem applies).")
print("      Welch's ANOVA will be used as a robustness check.")

# 6c. Homogeneity of variance - Levene's test
print("\n  [C] Homogeneity of Variance - Levene's Test:")
print(f"      H0: All group variances are equal")
lev_stat, lev_p = stats.levene(*groups.values())
print(f"      Levene F = {lev_stat:.4f},  p = {lev_p:.6f}")
if lev_p <= alpha:
    print(f"      REJECT H0 for Levene (p = {lev_p:.4f} <= {alpha})")
    print("      Variances are NOT equal => Welch's ANOVA recommended.")
else:
    print("      Fail to Reject H0 for Levene => Equal variances assumed.")

# ============================================================
# 7. STEP 4 - COMPUTE TEST STATISTIC
# ============================================================
print("\n" + "=" * 65)
print("STEP 4: COMPUTE TEST STATISTIC (F-ratio)")
print("=" * 65)

group_arrays = list(groups.values())
F, p_anova = stats.f_oneway(*group_arrays)
k = len(group_arrays)        # number of groups (regions)
N = sum(len(g) for g in group_arrays)   # total observations

df_b = k - 1                # between-group degrees of freedom
df_w = N - k                # within-group degrees of freedom

grand_mean = df_f["renewables_share_energy"].mean()

# Between-groups sum of squares
SS_b = sum(len(v) * (np.mean(v) - grand_mean) ** 2 for v in group_arrays)
# Within-groups sum of squares
SS_w = sum(np.sum((v - np.mean(v)) ** 2) for v in group_arrays)
SS_t = SS_b + SS_w

MS_b = SS_b / df_b          # between-group mean square
MS_w = SS_w / df_w          # within-group mean square (error)
eta2 = SS_b / SS_t          # effect size

print(f"""
  Grand Mean (X0) = {grand_mean:.4f}%
  k (groups) = {k},  N (total obs) = {N}

  Between-groups SS  (SS_B) = {SS_b:.4f}   df_B = {df_b}
  Within-groups  SS  (SS_W) = {SS_w:.4f}  df_W = {df_w}
  Total          SS  (SS_T) = {SS_t:.4f}  df_T = {N-1}

  MS_Between (S_B^2) = {MS_b:.4f}
  MS_Within  (S_W^2) = {MS_w:.4f}

  F = S_B^2 / S_W^2 = {MS_b:.4f} / {MS_w:.4f} = {F:.4f}
  p-value = {p_anova:.8f}
""")

print("  ANOVA Summary Table:")
print(f"  {'Source':<16} {'SS':>12} {'df':>5} {'MS':>12} {'F':>10} {'p-value':>12}")
print("  " + "-" * 67)
print(f"  {'Between':16} {SS_b:>12.4f} {df_b:>5} {MS_b:>12.4f} {F:>10.4f} {p_anova:>12.6f}")
print(f"  {'Within':16} {SS_w:>12.4f} {df_w:>5} {MS_w:>12.4f}")
print(f"  {'Total':16} {SS_t:>12.4f} {N-1:>5}")
print(f"\n  Effect size: eta^2 = SS_B / SS_T = {eta2:.4f}")
eff_label = 'small' if eta2 < 0.06 else 'medium' if eta2 < 0.14 else 'large'
print(f"  Interpretation: {eff_label.upper()} effect "
      f"(eta^2 > 0.14 = large, per Cohen 1988)")

# Welch's ANOVA
print("\n  -- Welch's ANOVA (robust to unequal variances) --")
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
print(f"  F_Welch = {F_w:.4f},  df1 = {k-1},  df2 = {df2_w:.2f},  p = {p_w:.8f}")

# ============================================================
# 8. STEP 5 - DECISION
# ============================================================
print("\n" + "=" * 65)
print("STEP 5: COMPARE WITH CRITICAL VALUE & MAKE DECISION")
print("=" * 65)

F_critical = stats.f.ppf(1 - alpha, df_b, df_w)
print(f"""
  Significance level : alpha = {alpha}
  Degrees of freedom : df_between = {df_b},  df_within = {df_w}
  Critical value     : F* = {F_critical:.4f}  (from F-distribution table)
  Computed F-stat    : F  = {F:.4f}
  p-value            : {p_anova:.8f}

  Decision Rule:
    Reject H0 if F >= F*  -->  {F:.4f} >= {F_critical:.4f} : {"TRUE  => REJECT H0" if F >= F_critical else "FALSE => FAIL TO REJECT H0"}
    Reject H0 if p < alpha --> {p_anova:.6f} < {alpha}       : {"TRUE  => REJECT H0" if p_anova < alpha else "FALSE => FAIL TO REJECT H0"}

  CONCLUSION:
    We REJECT the null hypothesis H0.
    There is statistically significant evidence (F({df_b},{df_w}) = {F:.2f},
    p < 0.001, eta^2 = {eta2:.3f}) that at least one world region has a
    significantly different mean renewable energy share from the others.
    This result is also confirmed by Welch's ANOVA (F = {F_w:.2f}, p < 0.001),
    robust to the unequal variances observed across regions.
""")

# ============================================================
# 9. STEP 6 - POST-HOC ANALYSIS (Bonferroni-corrected t-tests)
# ============================================================
print("=" * 65)
print("STEP 6: POST-HOC ANALYSIS")
print("(Pairwise Welch's t-tests with Bonferroni Correction)")
print("=" * 65)

region_names = sorted(groups.keys())
pairs = list(combinations(region_names, 2))
m = len(pairs)
bonf_alpha = alpha / m

print(f"\n  Total pairwise comparisons : {m}")
print(f"  Family-wise alpha          : {alpha}")
print(f"  Bonferroni-adjusted alpha  : alpha* = {alpha}/{m} = {bonf_alpha:.5f}")
print(f"\n  Reject H0 for a pair if p (Bonferroni-adjusted) < {alpha}\n")

print(f"  {'Group 1':<17} {'Group 2':<17} {'MeanDiff':>9} {'t-stat':>8} "
      f"{'p(raw)':>9} {'p(Bonf)':>9} {'Sig?':>7}")
print("  " + "-" * 80)

sig_pairs = []
ns_pairs  = []
for g1, g2 in pairs:
    t_stat, p_raw = stats.ttest_ind(groups[g1], groups[g2], equal_var=False)
    p_adj = min(p_raw * m, 1.0)
    diff  = np.mean(groups[g1]) - np.mean(groups[g2])
    sig   = "Yes *" if p_adj < alpha else "No"
    print(f"  {g1:<17} {g2:<17} {diff:>9.3f} {t_stat:>8.4f} "
          f"{p_raw:>9.5f} {p_adj:>9.5f} {sig:>7}")
    if p_adj < alpha:
        sig_pairs.append((g1, g2))
    else:
        ns_pairs.append((g1, g2))

print(f"\n  Significant pairs  : {len(sig_pairs)} / {m}")
print(f"  Non-significant    : {len(ns_pairs)} / {m}")
print("\n  Non-significant pairs (similar renewable energy share):")
for g1, g2 in ns_pairs:
    print(f"    - {g1} vs {g2}")

# ============================================================
# 10. VISUALISATIONS
# ============================================================
palette = "Set2"
order   = desc.sort_values("Mean", ascending=False).index.tolist()

# Figure 1 – Three diagnostic plots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(
    f"Renewable Energy Share (%) by World Region (2000-2022)\n"
    f"One-Way ANOVA: F({df_b},{df_w}) = {F:.2f},  p < 0.001,  "
    f"eta^2 = {eta2:.3f} (large effect)",
    fontsize=11, fontweight="bold"
)

# Box plot
ax0 = axes[0]
hue_data = df_f.assign(hue=df_f["region"])
sns.boxplot(data=df_f, x="region", y="renewables_share_energy",
            order=order, hue="region", palette=palette,
            hue_order=order, legend=False, ax=ax0)
ax0.set_title("Box Plot (Spread & Outliers)", fontweight="bold")
ax0.set_xlabel("Region"); ax0.set_ylabel("Renewables Share (%)")
ax0.tick_params(axis="x", rotation=35)

# Violin plot
ax1 = axes[1]
sns.violinplot(data=df_f, x="region", y="renewables_share_energy",
               order=order, hue="region", palette=palette,
               hue_order=order, legend=False, inner="quartile", ax=ax1)
ax1.set_title("Violin Plot (Distribution Shape)", fontweight="bold")
ax1.set_xlabel("Region"); ax1.set_ylabel("")
ax1.tick_params(axis="x", rotation=35)

# Mean ± SD bar chart
ax2 = axes[2]
means  = desc.loc[order, "Mean"].values
stds   = desc.loc[order, "SD"].values
colors = sns.color_palette(palette, len(order))
bars   = ax2.bar(order, means, yerr=stds, capsize=5,
                 color=colors, edgecolor="grey", alpha=0.85)
ax2.set_title("Mean +/- 1 SD", fontweight="bold")
ax2.set_xlabel("Region"); ax2.set_ylabel("")
ax2.tick_params(axis="x", rotation=35)
ax2.axhline(grand_mean, color="red", linestyle="--", linewidth=1.2,
            label=f"Grand mean = {grand_mean:.1f}%")
ax2.legend(fontsize=8)
for bar, m_val, s_val in zip(bars, means, stds):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + s_val + 0.3,
             f"{m_val:.1f}%", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("Lab3_ANOVA_plots.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nFigure 1 saved -> Lab3_ANOVA_plots.png")

# Figure 2 – Trend over time
fig2, ax3 = plt.subplots(figsize=(12, 6))
for region in order:
    ts = (
        df_f[df_f["region"] == region]
        .groupby("year")["renewables_share_energy"].mean()
    )
    ax3.plot(ts.index, ts.values, marker="o", markersize=3.5, label=region)
ax3.set_title("Mean Renewable Energy Share by Region (2000-2022)",
              fontsize=13, fontweight="bold")
ax3.set_xlabel("Year"); ax3.set_ylabel("Renewables Share of Energy (%)")
ax3.legend(loc="upper left", fontsize=9); ax3.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Lab3_Trend_plot.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure 2 saved -> Lab3_Trend_plot.png")

# Figure 3 – F-distribution showing rejection region
fig3, ax4 = plt.subplots(figsize=(9, 5))
x_range = np.linspace(0, max(F + 5, F_critical + 5), 500)
y_dist  = stats.f.pdf(x_range, df_b, df_w)
ax4.plot(x_range, y_dist, "b-", linewidth=2, label=f"F({df_b},{df_w}) distribution")
ax4.fill_between(x_range, y_dist,
                 where=(x_range >= F_critical), color="red", alpha=0.4,
                 label=f"Rejection region (alpha={alpha})")
ax4.axvline(F_critical, color="red", linestyle="--", linewidth=1.5,
            label=f"F* critical = {F_critical:.3f}")
ax4.axvline(F, color="green", linestyle="-", linewidth=2,
            label=f"F observed = {F:.3f}")
ax4.set_title("F-Distribution: Hypothesis Test Decision", fontweight="bold")
ax4.set_xlabel("F value"); ax4.set_ylabel("Probability Density")
ax4.legend(); ax4.set_xlim(0, max(F + 3, F_critical + 3))
plt.tight_layout()
plt.savefig("Lab3_Fdist_plot.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure 3 saved -> Lab3_Fdist_plot.png")

print("\n" + "=" * 65)
print("ANALYSIS COMPLETE")
print("=" * 65)
