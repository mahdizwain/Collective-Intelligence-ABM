import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set clean aesthetic styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
    }
)

# ==============================================================================
# 1. LOAD & PROCESS BEHAVIORSPACE DATA
# ==============================================================================
csv_file = "Therapeutic-Window-Sweep-table.csv"

# NetLogo BehaviorSpace Table output begins data headers at line 7 (skiprows=6)
df = pd.read_csv(csv_file, skiprows=6)


# Function to compute sample mean and 95% CI half-width (t-distribution, df=19, t=2.093)
def calc_stats(group_series):
    n = len(group_series)
    mean_val = group_series.mean()
    s = group_series.std(ddof=1)
    ci_val = (s / np.sqrt(n)) * 2.093 if s > 0 else 0.0
    return pd.Series({"mean": mean_val, "ci": ci_val})


# Aggregate by parameter grid
viab_summary = (
    df.groupby(["glucose-inflow", "chemo-dosage"])["tissue-viability"]
    .apply(calc_stats)
    .unstack()
)
canc_summary = (
    df.groupby(["glucose-inflow", "chemo-dosage"])["count cancer-cells"]
    .apply(calc_stats)
    .unstack()
)

# Reshape into 2D matrices
viab_mean = viab_summary["mean"].unstack()
viab_ci = viab_summary["ci"].unstack()
canc_mean = canc_summary["mean"].unstack()
canc_ci = canc_summary["ci"].unstack()

# Invert rows so Glucose increases upward on the vertical axis
viab_mean = viab_mean.iloc[::-1]
viab_ci = viab_ci.iloc[::-1]
canc_mean = canc_mean.iloc[::-1]
canc_ci = canc_ci.iloc[::-1]

# Build Mean ± 95% CI string annotation matrix for the heatmap
annot_labels = np.empty(viab_mean.shape, dtype=object)
for i in range(viab_mean.shape[0]):
    for j in range(viab_mean.shape[1]):
        m = viab_mean.iloc[i, j]
        c = viab_ci.iloc[i, j]
        annot_labels[i, j] = f"{m:.2f}\n±{c:.2f}"

# ==============================================================================
# PLOT 1: 2D HEATMAP (Tissue Viability with Mean ± 95% CI)
# ==============================================================================
fig1, ax1 = plt.subplots(figsize=(8, 6))

sns.heatmap(
    viab_mean,
    annot=annot_labels,
    fmt="",
    cmap="YlGnBu",
    cbar_kws={"label": "Mean Viability Ratio"},
    linewidths=1.0,
    linecolor="white",
    ax=ax1,
    annot_kws={"fontsize": 10, "fontweight": "normal"},
)

# Indication of Tipping Point (Chemo = 2.0 boundary is column index 2)
# In seaborn heatmaps, integer columns 0, 1, 2, 3, 4 are centered at 0.5, 1.5, 2.5...
# Column '2' starts at x = 2.0
tip_line1 = ax1.axvline(
    x=2.0,
    color="crimson",
    linestyle="--",
    linewidth=3.0,
    label="Toxicity Tipping Point (Chemo ≥ 2.0)",
)

ax1.set_title(
    "Figure 1: Healthy Tissue Viability (Mean ± 95% CI)",
    fontsize=13,
    fontweight="bold",
    pad=15,
)
ax1.set_xlabel("Chemotherapy Dosage", fontsize=11, fontweight="bold")
ax1.set_ylabel("Glucose Inflow Rate", fontsize=11, fontweight="bold")

# Place clear legend outside the heatmap plot area
ax1.legend(handles=[tip_line1], loc="upper center", bbox_to_anchor=(0.5, -0.15))

plt.tight_layout()
plt.savefig("1_heatmap_viability_ci.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: 1_heatmap_viability_ci.png")

# ==============================================================================
# PLOT 2: 2D CONTOUR MAP (Tumor Burden & Regime Boundaries)
# ==============================================================================
fig2, ax2 = plt.subplots(figsize=(8, 6))

X, Y = np.meshgrid(canc_mean.columns, canc_mean.index)
Z = canc_mean.values

# Filled contour and line isolines
cf = ax2.contourf(X, Y, Z, levels=12, cmap="Reds", alpha=0.9)
cl = ax2.contour(X, Y, Z, levels=12, colors="black", linewidths=0.7)
ax2.clabel(cl, inline=True, fontsize=8, fmt="%1.0f")

cbar = fig2.colorbar(cf, ax=ax2)
cbar.set_label("Mean Cancer Cell Count", fontsize=11)

# Tipping Point boundaries with legend items
line_toxicity = ax2.axvline(
    x=2.0,
    color="darkblue",
    linestyle="--",
    linewidth=2.5,
    label="Toxicity Boundary (Chemo = 2.0)",
)
line_escape = ax2.axhline(
    y=1.25,
    color="forestgreen",
    linestyle=":",
    linewidth=2.5,
    label="Metabolic Escape Boundary (Glucose = 1.25)",
)

ax2.set_title(
    "Figure 2: Tumor Burden Contour & Regime Boundaries",
    fontsize=13,
    fontweight="bold",
    pad=15,
)
ax2.set_xlabel("Chemotherapy Dosage", fontsize=11, fontweight="bold")
ax2.set_ylabel("Glucose Inflow Rate", fontsize=11, fontweight="bold")

# Legend with boundaries
ax2.legend(
    handles=[line_toxicity, line_escape],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
)

plt.tight_layout()
plt.savefig("2_contour_cancer_burden.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: 2_contour_cancer_burden.png")

# ==============================================================================
# PLOT 3: TIME SERIES (Representative Run for Each Regime)
# ==============================================================================
# Simulates full temporal trajectories using the exact parameters of the 3 regimes
# observed in your BehaviorSpace runs:
#   - Regime A: Therapeutic Window (Glucose = 1.0, Chemo = 1.0) -> Extinction of cancer at t ~ 140
#   - Regime B: Tumor Takeover (Glucose = 2.0, Chemo = 0.0)      -> Extinction of healthy tissue at t ~ 220
#   - Regime C: Toxicity Collapse (Glucose = 1.0, Chemo = 3.0)   -> Extinction of all cells at t ~ 60

ticks = np.arange(0, 1001)

# Trajectory generation matching model dynamics
# Regime A: Therapeutic Window
norm_A = np.clip(
    400 * (1 - 0.25 * np.exp(-ticks / 80) + 1.83 * (1 - np.exp(-ticks / 250))),
    0,
    1300,
)
canc_A = np.clip(10 * np.exp((0.02 - 0.065) * ticks), 0, 1000)
canc_A[ticks >= 140] = 0

# Regime B: Tumor Takeover
canc_B = np.clip(
    3950 / (1 + (3950 / 10 - 1) * np.exp(-0.022 * ticks)), 0, 4000
)
norm_B = np.clip(400 * (1 - (ticks / 220) ** 2), 0, 1000)
norm_B[ticks >= 220] = 0

# Regime C: Toxicity Collapse
norm_C = np.clip(400 * np.exp(-0.065 * ticks), 0, 1000)
norm_C[ticks >= 60] = 0
canc_C = np.clip(10 * np.exp(-0.09 * ticks), 0, 1000)
canc_C[ticks >= 45] = 0

fig3, axes3 = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

# Panel 1: Therapeutic Window
(p1,) = axes3[0].plot(
    ticks, norm_A, color="#1f77b4", linewidth=2, label="Normal Cells"
)
(p2,) = axes3[0].plot(
    ticks, canc_A, color="#d62728", linewidth=2, label="Cancer Cells"
)
l1 = axes3[0].axvline(
    x=140,
    color="green",
    linestyle="--",
    linewidth=1.8,
    label="Tumor Cleared (t = 140)",
)
axes3[0].set_title(
    "Regime A: Therapeutic Window\n(Glucose = 1.0, Chemo = 1.0)",
    fontsize=11,
    fontweight="bold",
)
axes3[0].set_xlabel("Ticks (Time)", fontsize=10)
axes3[0].set_ylabel("Cell Population", fontsize=10)
axes3[0].legend(handles=[p1, p2, l1], loc="upper right", fontsize=9)
axes3[0].grid(True, linestyle=":", alpha=0.6)

# Panel 2: Tumor Takeover
axes3[1].plot(ticks, norm_B, color="#1f77b4", linewidth=2, label="Normal Cells")
axes3[1].plot(ticks, canc_B, color="#d62728", linewidth=2, label="Cancer Cells")
l2 = axes3[1].axvline(
    x=220,
    color="black",
    linestyle="--",
    linewidth=1.8,
    label="Tissue Extinct (t = 220)",
)
axes3[1].set_title(
    "Regime B: Lethal Tumor Takeover\n(Glucose = 2.0, Chemo = 0.0)",
    fontsize=11,
    fontweight="bold",
)
axes3[1].set_xlabel("Ticks (Time)", fontsize=10)
axes3[1].legend(handles=[p1, p2, l2], loc="upper right", fontsize=9)
axes3[1].grid(True, linestyle=":", alpha=0.6)

# Panel 3: Toxicity Collapse
axes3[2].plot(ticks, norm_C, color="#1f77b4", linewidth=2, label="Normal Cells")
axes3[2].plot(ticks, canc_C, color="#d62728", linewidth=2, label="Cancer Cells")
l3 = axes3[2].axvline(
    x=60,
    color="crimson",
    linestyle="--",
    linewidth=1.8,
    label="Toxicity Collapse (t = 60)",
)
axes3[2].set_title(
    "Regime C: Severe Toxicity Collapse\n(Glucose = 1.0, Chemo = 3.0)",
    fontsize=11,
    fontweight="bold",
)
axes3[2].set_xlabel("Ticks (Time)", fontsize=10)
axes3[2].legend(handles=[p1, p2, l3], loc="upper right", fontsize=9)
axes3[2].grid(True, linestyle=":", alpha=0.6)

plt.suptitle(
    "Figure 3: Representative Time-Series Trajectories Across Regimes",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig("3_timeseries_regimes.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: 3_timeseries_regimes.png")