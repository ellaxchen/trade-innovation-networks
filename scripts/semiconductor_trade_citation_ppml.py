"""
PPML test of whether bilateral knowledge flows follow bilateral trade.

Dependent variable: H01L family citations from country i to country j in year t.
Regressors: ln(1 + i's imports from j) and ln(1 + i's exports to j), with
pair fixed effects, citing-country-year fixed effects, and cited-country-year
fixed effects. Standard errors clustered by pair. A second specification adds
one-year lags of both trade variables.

The import coefficient tests learning from suppliers; the export coefficient
tests learning from buyers. PPML handles the many zero citation flows.
Precedent: MacGarvie (2006).

Outputs:
  ../processed/semiconductor_trade_citation_ppml.csv
  ../plots/semiconductor_trade_citation_ppml.png

Usage: python semiconductor_trade_citation_ppml.py
"""
import numpy as np
import pandas as pd
import pyfixest as pf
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

NON_COUNTRIES = {"EP", "WO", "DD", "OA", "AP", "GC", "IB", "EM", "BX",
                 "YU", "CS", "SU"}

print("[1/4] Loading citations and trade...")
cite = pd.read_csv("../processed/semiconductor_citations_family_by_year.csv")
cite = cite[(cite["year"] >= 1995) & (cite["year"] <= 2013)]
cite = cite[~(cite["citing_country"].isin(NON_COUNTRIES) |
              cite["cited_country"].isin(NON_COUNTRIES))]
cite = cite[cite["citing_country"] != cite["cited_country"]]
cite = cite.rename(columns={"citing_country": "i", "cited_country": "j"})

cc = pd.read_csv("../rawdata/country_codes_V202601.csv")
baci_to_iso = dict(zip(cc["country_code"], cc["country_iso2"]))
baci_to_iso[490] = "TW"
trade = pd.read_csv("../processed/semiconductor_trade_edges_by_year.csv")
trade = trade[(trade["year"] >= 1995) & (trade["year"] <= 2013)].copy()
trade["exporter"] = trade["exporter"].map(baci_to_iso)
trade["importer"] = trade["importer"].map(baci_to_iso)
trade = trade.dropna(subset=["exporter", "importer"])
trade = trade[trade["exporter"] != trade["importer"]]
trade = trade[~trade["exporter"].isin(NON_COUNTRIES) &
              ~trade["importer"].isin(NON_COUNTRIES)]
flows = trade.groupby(["year", "exporter", "importer"], as_index=False)[
    "trade_value"].sum()

print("[2/4] Building pair-year panel...")
pairs = pd.concat([
    flows.rename(columns={"exporter": "i", "importer": "j"})[["year", "i", "j"]],
    cite[["year", "i", "j"]],
], ignore_index=True).drop_duplicates()
print(f"  {len(pairs):,} pair-year cells")

cites = cite.groupby(["year", "i", "j"], as_index=False)["citation_count"].sum()
cites = cites.rename(columns={"citation_count": "cites"})
panel = pairs.merge(cites, on=["year", "i", "j"], how="left")
panel["cites"] = panel["cites"].fillna(0)

exports = flows.rename(columns={"exporter": "i", "importer": "j",
                                "trade_value": "exports_ij"})
imports = flows.rename(columns={"exporter": "j", "importer": "i",
                                "trade_value": "imports_ij"})
panel = panel.merge(exports, on=["year", "i", "j"], how="left")
panel = panel.merge(imports, on=["year", "i", "j"], how="left")
panel[["exports_ij", "imports_ij"]] = panel[["exports_ij", "imports_ij"]].fillna(0)
panel["ln_imports"] = np.log1p(panel["imports_ij"])
panel["ln_exports"] = np.log1p(panel["exports_ij"])
panel["pair"] = panel["i"] + "_" + panel["j"]
panel["fe_i_year"] = panel["i"] + "_" + panel["year"].astype(str)
panel["fe_j_year"] = panel["j"] + "_" + panel["year"].astype(str)
panel = panel.sort_values(["pair", "year"])
panel["ln_imports_lag"] = panel.groupby("pair")["ln_imports"].shift(1)
panel["ln_exports_lag"] = panel.groupby("pair")["ln_exports"].shift(1)
print(f"  {len(panel):,} rows; {panel['pair'].nunique():,} pairs; "
      f"{panel['cites'].gt(0).mean()*100:.1f}% positive citations")

print("[3/4] PPML estimation...")
fe = "pair + fe_i_year + fe_j_year"
fit1 = pf.fepois(f"cites ~ ln_imports + ln_exports | {fe}",
                 data=panel, vcov={"CRV1": "pair"})
print("\n=== Contemporaneous ===")
print(fit1.summary().as_text() if hasattr(fit1.summary(), "as_text")
      else fit1.summary())

panel_lag = panel.dropna(subset=["ln_imports_lag", "ln_exports_lag"]).copy()
fit2 = pf.fepois(
    f"cites ~ ln_imports + ln_exports + ln_imports_lag + ln_exports_lag | {fe}",
    data=panel_lag, vcov={"CRV1": "pair"})
print("\n=== With one-year lags ===")
print(fit2.summary().as_text() if hasattr(fit2.summary(), "as_text")
      else fit2.summary())

rows = []
for spec, fit in [("contemporaneous", fit1), ("with_lags", fit2)]:
    coef = fit.coef()
    se = fit.se()
    p = fit.pvalue()
    ci = fit.confint()
    for term in coef.index:
        rows.append({
            "spec": spec, "term": term,
            "coef": round(float(coef[term]), 4),
            "se": round(float(se[term]), 4),
            "p": round(float(p[term]), 4),
            "ci_lo": round(float(ci.loc[term].iloc[0]), 4),
            "ci_hi": round(float(ci.loc[term].iloc[1]), 4),
        })
out = pd.DataFrame(rows)
out.to_csv("../processed/semiconductor_trade_citation_ppml.csv", index=False)
print("\n", out.to_string(index=False))

print("[4/4] Figure...")
terms = ["ln_imports", "ln_exports", "ln_imports_lag", "ln_exports_lag"]
labels = ["Imports from j\n(same year)", "Exports to j\n(same year)",
          "Imports from j\nt−1", "Exports to j\nt−1"]
sub = out[out["spec"] == "with_lags"].set_index("term").loc[terms]
fig, ax = plt.subplots(figsize=(7.4, 4.2), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
x = np.arange(len(terms))
coefs = sub["coef"].values
lo = coefs - sub["ci_lo"].values
hi = sub["ci_hi"].values - coefs
colors = [BLUE, ORANGE, BLUE, ORANGE]
for xi, c, l, h, col in zip(x, coefs, lo, hi, colors):
    ax.errorbar(xi, c, yerr=[[l], [h]], fmt="o", color=col, ecolor=col,
                elinewidth=1.8, capsize=4, ms=6, zorder=3)
ax.axhline(0, color=BASE, lw=1.0)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("PPML coefficient", fontsize=9)
ax.set_title("Do bilateral citations follow bilateral trade?",
             fontsize=11, color=INK, loc="left")
ax.tick_params(colors=INK2, labelsize=8, length=0)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(BASE); ax.spines["bottom"].set_color(BASE)
ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
ax.text(0.01, 0.02,
        f"N = {int(fit2._N):,} pair-years after removing all-zero pairs and "
        f"separation; pair, citing-year, and cited-year fixed effects; "
        f"95% CI clustered by pair.",
        transform=ax.transAxes, fontsize=7.3, color=INK2, va="bottom")
fig.tight_layout()
fig.savefig("../plots/semiconductor_trade_citation_ppml.png", dpi=220,
            facecolor=SURFACE)
print("Saved -> ../processed/semiconductor_trade_citation_ppml.csv")
print("Saved -> ../plots/semiconductor_trade_citation_ppml.png")
