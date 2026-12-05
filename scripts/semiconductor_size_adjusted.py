"""
Size-adjusted agreement between trade and knowledge centrality.

For each year, regress ln(knowledge PageRank) and ln(trade PageRank) on
ln(GDP) and correlate the residuals. This asks how much rank agreement
remains once country size is removed.

GDP: World Bank WDI (NY.GDP.MKTP.CD, current US$) for all countries except
Taiwan; Taiwan from the IMF World Economic Outlook (NGDPD, current US$).

Outputs:
  ../processed/gdp_1995_2013.csv
  ../processed/semiconductor_size_adjusted.csv

Usage: python semiconductor_size_adjusted.py
"""
import json
import urllib.request

import numpy as np
import pandas as pd

WDI_COUNTRIES = ("https://api.worldbank.org/v2/country?format=json&per_page=400")
WDI_GDP = ("https://api.worldbank.org/v2/country/all/indicator/"
           "NY.GDP.MKTP.CD?date=1995:2013&format=json&per_page=20000")
IMF_TAIWAN = "https://www.imf.org/external/datamapper/api/v1/NGDPD/TWN"


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


print("[1/3] Fetching WDI country map and GDP...")
countries = get_json(WDI_COUNTRIES)[1]
iso3_to_iso2 = {
    c["id"]: c["iso2Code"] for c in countries
    if c.get("iso2Code") and len(c.get("iso2Code", "")) == 2
}
wdi = get_json(WDI_GDP)[1]
rows = []
for rec in wdi:
    v = rec.get("value")
    if v is None:
        continue
    iso2 = iso3_to_iso2.get(rec.get("countryiso3code", ""))
    if not iso2:
        continue
    rows.append({"country": iso2, "year": int(rec["date"]),
                 "gdp_usd": float(v), "source": "WDI"})
gdp = pd.DataFrame(rows)
print(f"  {len(gdp):,} WDI country-year observations")

print("[2/3] Fetching Taiwan GDP (IMF WEO)...")
imf = get_json(IMF_TAIWAN)
twn = imf.get("values", {}).get("NGDPD", {}).get("TWN", {})
tw_rows = []
for yr, v in twn.items():
    if 1995 <= int(yr) <= 2013 and v is not None:
        tw_rows.append({"country": "TW", "year": int(yr),
                        "gdp_usd": float(v) * 1e9, "source": "IMF WEO"})
if tw_rows:
    gdp = pd.concat([gdp, pd.DataFrame(tw_rows)], ignore_index=True)
print(f"  Taiwan observations: {len(tw_rows)}")

gdp = gdp.drop_duplicates(subset=["country", "year"], keep="last")
gdp = gdp.sort_values(["country", "year"])
gdp.to_csv("../processed/gdp_1995_2013.csv", index=False)
print(f"  Saved -> ../processed/gdp_1995_2013.csv ({len(gdp):,} rows)")

print("[3/3] Size-adjusted correlations...")
panel = pd.read_csv("../processed/semiconductor_analysis.csv")
panel = panel[(panel["year"] >= 1995) & (panel["year"] <= 2013)]
m = panel.merge(gdp[["country", "year", "gdp_usd"]],
                on=["country", "year"], how="inner")
m = m[(m["cite_pr"] > 0) & (m["trade_export_pr"] > 0) & (m["gdp_usd"] > 0)]

rows = []
for yr, sub in m.groupby("year"):
    if len(sub) < 8:
        continue
    lg = np.log(sub["gdp_usd"].values)
    lk = np.log(sub["cite_pr"].values)
    lt = np.log(sub["trade_export_pr"].values)
    # residualize each on a constant + log GDP
    X = np.column_stack([np.ones(len(lg)), lg])
    rk = lk - X @ np.linalg.lstsq(X, lk, rcond=None)[0]
    rt = lt - X @ np.linalg.lstsq(X, lt, rcond=None)[0]
    r = float(np.corrcoef(rk, rt)[0, 1])
    raw_r = float(np.corrcoef(lk, lt)[0, 1])
    # partial coefficient: ln knowledge on ln trade + ln GDP
    Xp = np.column_stack([np.ones(len(lg)), lt, lg])
    beta = np.linalg.lstsq(Xp, lk, rcond=None)[0]
    resid = lk - Xp @ beta
    se = np.sqrt((resid @ resid) / (len(lk) - 3) *
                 np.linalg.inv(Xp.T @ Xp)[1, 1])
    rows.append({"year": int(yr), "n": int(len(sub)),
                 "raw_r_ln": round(raw_r, 3),
                 "residual_r": round(r, 3),
                 "partial_coef": round(float(beta[1]), 3),
                 "partial_t": round(float(beta[1] / se), 2)})

out = pd.DataFrame(rows)
out.to_csv("../processed/semiconductor_size_adjusted.csv", index=False)
print(out.to_string(index=False))
print(f"\n  Mean residual r: {out['residual_r'].mean():.3f} "
      f"(range {out['residual_r'].min():.3f} to {out['residual_r'].max():.3f})")
print(f"  Mean partial t: {out['partial_t'].mean():.2f}")
print("\nDone.")
