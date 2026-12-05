"""
Pooled lead-lag regression for the semiconductor networks.

Instead of country-by-country correlations on 18 first differences, pool the
countries and estimate

  Δln(knowledge PageRank)_it =
      Σ_k β_k Δln(trade PageRank)_{i,t-k} + country FE + year FE + ε

for k = -3..+3, cluster by country, with a wild cluster bootstrap. Year FE
absorb global technology cycles; the pooled sample raises power. This improves
power, not identification.

Outputs:
  ../processed/semiconductor_pooled_lead_lag.csv
  ../plots/semiconductor_pooled_lead_lag.png

Usage: python semiconductor_pooled_lead_lag.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
rng = np.random.default_rng(42)

print("[1/4] Building country-year panel...")
p = pd.read_csv("../processed/semiconductor_analysis.csv")
p = p[(p["year"] >= 1995) & (p["year"] <= 2013)]
p = p[(p["cite_pr"] > 0) & (p["trade_export_pr"] > 0)].copy()
vol = (p["cite_pr"] + p["trade_export_pr"]).groupby(p["country"]).sum()
n_years = p.groupby("country")["year"].nunique()
countries = [c for c in vol.sort_values(ascending=False).index
             if n_years.get(c, 0) >= 10][:20]
p = p[p["country"].isin(countries)].sort_values(["country", "year"]).copy()
print(f"  {len(countries)} countries: {', '.join(countries)}")

p["ln_k"] = np.log(p["cite_pr"])
p["ln_t"] = np.log(p["trade_export_pr"])
p["dk"] = p.groupby("country")["ln_k"].diff()
p["dt"] = p.groupby("country")["ln_t"].diff()
for k in [1, 2, 3]:
    p[f"lead{k}"] = p.groupby("country")["dt"].shift(k)      # trade leads
    p[f"follow{k}"] = p.groupby("country")["dt"].shift(-k)   # trade follows
p["same"] = p["dt"]

terms = ["lead3", "lead2", "lead1", "same", "follow1", "follow2", "follow3"]
df = p.dropna(subset=["dk"] + terms).copy()
df["country"] = df["country"].astype("category")
print(f"  {len(df):,} country-year observations; "
      f"{df['country'].nunique()} clusters")

print("[2/4] Fitting FE model with cluster-robust SE...")
formula = "dk ~ " + " + ".join(terms) + " + C(country) + C(year)"
model = smf.ols(formula, data=df).fit(
    cov_type="cluster", cov_kwds={"groups": df["country"]})
y = np.asarray(model.model.endog)
X = np.asarray(model.model.exog)
names = list(model.model.exog_names)
term_idx = [names.index(t) for t in terms]
fitted = np.asarray(model.fittedvalues)
resid = y - fitted
groups = df["country"].astype(str).values
unique_groups = np.unique(groups)
group_pos = {g: i for i, g in enumerate(unique_groups)}
row_group = np.array([group_pos[g] for g in groups])

print("[3/4] Wild cluster bootstrap (999 draws)...")
n_draws = 999
boot_ci = {t: [] for t in terms}
boot_p = {t: [] for t in terms}
for t, j in zip(terms, term_idx):
    # unrestricted wild bootstrap for the CI
    draws = []
    for _ in range(n_draws):
        w = rng.choice([-1.0, 1.0], size=len(unique_groups))[row_group]
        ystar = fitted + resid * w
        beta = np.linalg.lstsq(X, ystar, rcond=None)[0]
        draws.append(beta[j])
    boot_ci[t] = np.percentile(draws, [2.5, 97.5])

    # restricted (null = 0) wild bootstrap for the p-value
    Xr = np.delete(X, j, axis=1)
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    fit_r = Xr @ br
    res_r = y - fit_r
    null_draws = []
    for _ in range(n_draws):
        w = rng.choice([-1.0, 1.0], size=len(unique_groups))[row_group]
        ystar = fit_r + res_r * w
        beta = np.linalg.lstsq(X, ystar, rcond=None)[0]
        null_draws.append(beta[j])
    null_draws = np.array(null_draws)
    boot_p[t] = float(np.mean(np.abs(null_draws) >= abs(model.params[t])))

rows = []
for t in terms:
    rows.append({
        "term": t,
        "coef": round(float(model.params[t]), 4),
        "se_cluster": round(float(model.bse[t]), 4),
        "p_cluster": round(float(model.pvalues[t]), 4),
        "ci_lo_wild": round(float(boot_ci[t][0]), 4),
        "ci_hi_wild": round(float(boot_ci[t][1]), 4),
        "p_wild": round(float(boot_p[t]), 4),
    })
out = pd.DataFrame(rows)
out.to_csv("../processed/semiconductor_pooled_lead_lag.csv", index=False)
print(out.to_string(index=False))

print("[4/4] Country-specific checks...")
de_fr = {}
for c in ["DE", "FR"]:
    q = p[p["country"] == c].dropna(subset=["dk", "dt"])
    de_fr[c] = float(np.corrcoef(q["dk"], q["dt"])[0, 1])
    print(f"  {c}: lag-0 correlation = {de_fr[c]:+.3f} (n={len(q)})")

# figure
labels = ["t−3", "t−2", "t−1", "t", "t+1", "t+2", "t+3"]
fig, ax = plt.subplots(figsize=(7.6, 4.4), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
xpos = np.arange(len(terms))
coefs = out["coef"].values
lo = coefs - out["ci_lo_wild"].values
hi = out["ci_hi_wild"].values - coefs
ax.errorbar(xpos, coefs, yerr=[lo, hi], fmt="o", color=BLUE, ecolor=BLUE,
            elinewidth=1.6, capsize=3, ms=5, zorder=3)
ax.axhline(0, color=BASE, lw=1.0)
ax.axvline(3, color=GRID, lw=1.2, zorder=0)
ax.set_xticks(xpos)
ax.set_xticklabels(labels, fontsize=9)
ax.set_xlabel("change in trade (year relative to knowledge change)", fontsize=9)
ax.set_ylabel("coefficient on Δln trade", fontsize=9)
ax.set_title("Pooled association between trade and knowledge changes",
             fontsize=11, color=INK, loc="left")
ax.tick_params(colors=INK2, labelsize=8, length=0)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(BASE); ax.spines["bottom"].set_color(BASE)
ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
ax.text(0.01, 0.02,
        f"N = {len(df)} country-years; {df['country'].nunique()} countries; "
        f"country and year FE; 95% wild cluster bootstrap intervals.\n"
        f"Germany lag-0 r = {de_fr['DE']:+.2f}; France lag-0 r = {de_fr['FR']:+.2f}.",
        transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
fig.tight_layout()
fig.savefig("../plots/semiconductor_pooled_lead_lag.png", dpi=220,
            facecolor=SURFACE)
print("Saved -> ../processed/semiconductor_pooled_lead_lag.csv")
print("Saved -> ../plots/semiconductor_pooled_lead_lag.png")
