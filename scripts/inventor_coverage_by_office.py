"""
Inventor-country coverage by filing office for H01L families.

Tests Professor Liu's concern: JP and CN patents often do not report inventor
countries, so an inventor-country sample may be selected toward
internationally filed patents.

Output: ../processed/inventor_coverage_by_office.csv

Usage: python inventor_coverage_by_office.py
"""
import pandas as pd

print("[1/3] H01L applications...")
cpc = pd.read_parquet(
    "../rawdata/tls224.parquet", columns=["appln_id", "cpc_class_symbol"])
h01l_apps = set(cpc.loc[
    cpc["cpc_class_symbol"].str.startswith("H01L", na=False), "appln_id"
].unique())
del cpc
print(f"  {len(h01l_apps):,} H01L applications")

print("[2/3] tls201 + inventor country...")
apps = pd.read_parquet(
    "../rawdata/tls201.parquet",
    columns=["appln_id", "docdb_family_id", "appln_auth", "appln_filing_year"],
)
apps = apps.dropna(subset=["docdb_family_id", "appln_filing_year"])
apps["is_h01l_app"] = apps["appln_id"].isin(h01l_apps)
h01l_fams = set(apps.loc[apps["is_h01l_app"], "docdb_family_id"].unique())
apps = apps[apps["docdb_family_id"].isin(h01l_fams)].copy()
print(f"  {len(apps):,} applications in {len(h01l_fams):,} H01L families")

inv = pd.read_parquet("../processed/appln_inventor_country.parquet")
apps = apps.merge(inv, on="appln_id", how="left")
del inv

print("[3/3] Family-level coverage...")
apps = apps.sort_values(["docdb_family_id", "appln_filing_year"])
fam = apps.drop_duplicates("docdb_family_id", keep="first")[
    ["docdb_family_id", "appln_auth"]
].set_index("docdb_family_id")
inv_fams = set(apps.loc[apps["inventor_country"].notna(), "docdb_family_id"].unique())
fam["has_inventor"] = fam.index.isin(inv_fams)
del apps

known = {"US", "JP", "CN", "KR", "TW", "DE", "EP", "WO"}
fam["office"] = fam["appln_auth"].where(fam["appln_auth"].isin(known), "Other")
out = fam.groupby("office", as_index=False).agg(
    families=("appln_auth", "size"),
    with_inventor=("has_inventor", "sum"),
)
out["coverage_pct"] = (out["with_inventor"] / out["families"] * 100).round(1)
order = ["US", "JP", "CN", "KR", "TW", "DE", "EP", "WO", "Other"]
out["office"] = pd.Categorical(out["office"], categories=order, ordered=True)
out = out.sort_values("office")
out.to_csv("../processed/inventor_coverage_by_office.csv", index=False)
print(out.to_string(index=False))
print(f"\n  Overall H01L family coverage: "
      f"{out['with_inventor'].sum()/out['families'].sum()*100:.1f}%")
print("\nDone.")
