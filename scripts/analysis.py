"""Customer segmentation, churn and lifetime value from two years of real online-retail transactions.

Data: Online Retail, UCI Machine Learning Repository (CC BY 4.0), Chen, Sain & Guo (2012). A UK-based online
gift retailer, all transactions 01/12/2010 - 09/12/2011. (The script also reads the two-year Online Retail II file.)

Honest evaluation: the churn and value models are trained at one cutoff and tested at a later one, each
predicting the following HORIZON months; no customer's future is used to build its own features.

Usage: python scripts/analysis.py <path to Online Retail.xlsx or online_retail_II.xlsx>
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, roc_auc_score, average_precision_score, roc_curve, mean_absolute_error
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr
from xgboost import XGBClassifier, XGBRegressor

SEED = 11
OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "data"); os.makedirs(OUT, exist_ok=True)
src = sys.argv[1]
cache = src + ".parquet"
if os.path.exists(cache):
    raw = pd.read_parquet(cache)
else:
    raw = pd.concat(pd.read_excel(src, sheet_name=None, dtype={"Invoice": str, "InvoiceNo": str, "StockCode": str}).values(), ignore_index=True)
    try: raw.astype({c: str for c in raw.columns if raw[c].dtype == object}).to_parquet(cache)
    except Exception: pass
raw = raw.rename(columns={"Customer ID": "customer", "CustomerID": "customer", "InvoiceDate": "date", "Price": "price", "UnitPrice": "price",
                          "Quantity": "qty", "Invoice": "invoice", "InvoiceNo": "invoice", "Country": "country"})
raw["invoice"] = raw["invoice"].astype(str); raw["StockCode"] = raw["StockCode"].astype(str)
rows_raw = len(raw)

# ---------------------------------------------------------------- cleaning (each step counted)
steps = [{"step": "Raw transaction lines", "rows": rows_raw}]
raw = raw.drop_duplicates(); steps.append({"step": "Exact duplicate lines removed", "rows": len(raw)})
raw = raw[raw["customer"].notna()]; steps.append({"step": "Lines without a customer ID removed", "rows": len(raw)})
cancel = raw["invoice"].astype(str).str.startswith("C")
returns_value = float((raw.loc[cancel, "qty"] * raw.loc[cancel, "price"]).sum())
df = raw[~cancel]; steps.append({"step": "Cancellations removed", "rows": len(df)})
nonprod = df["StockCode"].astype(str).str.upper().isin(["POST", "DOT", "M", "C2", "BANK CHARGES", "AMAZONFEE", "D", "CRUK", "PADS", "ADJUST", "ADJUST2", "TEST001", "TEST002", "S", "B"])
df = df[~nonprod & (df["qty"] > 0) & (df["price"] > 0)].copy(); steps.append({"step": "Postage, fees and zero-price lines removed", "rows": len(df)})
df["customer"] = df["customer"].astype(int).astype(str)
df["revenue"] = df["qty"] * df["price"]
df["month"] = df["date"].dt.to_period("M")

# ---------------------------------------------------------------- overview and EDA
inv = df.groupby("invoice").agg(date=("date", "first"), customer=("customer", "first"), revenue=("revenue", "sum"), country=("country", "first"))
monthly = df.groupby("month").agg(revenue=("revenue", "sum"), customers=("customer", "nunique"), orders=("invoice", "nunique"))
monthly = monthly[monthly.index < pd.Period("2011-12", "M")]          # December 2011 has only 9 days
country = inv.groupby("country")["revenue"].sum().sort_values(ascending=False)
top_c = country.head(8); other = country.iloc[8:].sum()
dh = inv.assign(dow=inv["date"].dt.dayofweek, hour=inv["date"].dt.hour).pivot_table(index="dow", columns="hour", values="revenue", aggfunc="count", fill_value=0)
dh = dh.reindex(index=range(7), fill_value=0)
hours = [h for h in dh.columns if dh[h].sum() > 0]
overview = {"customers": int(df["customer"].nunique()), "orders": int(inv.shape[0]), "revenue": round(float(df["revenue"].sum()), 0),
            "products": int(df["StockCode"].nunique()), "countries": int(df["country"].nunique()), "start": str(df["date"].min().date()), "end": str(df["date"].max().date()),
            "lines_clean": int(len(df)), "returns_value": round(returns_value, 0),
            "aov": round(float(inv["revenue"].mean()), 2), "uk_share": round(float(country.get("United Kingdom", 0) / country.sum() * 100), 1)}
# revenue concentration
cust_rev = df.groupby("customer")["revenue"].sum().sort_values(ascending=False)
overview["top20_share"] = round(float(cust_rev.head(int(len(cust_rev) * .2)).sum() / cust_rev.sum() * 100), 1)
lorenz = (cust_rev.cumsum() / cust_rev.sum()).values; lz_x = np.linspace(0, 1, 51)
lorenz_pts = [round(float(lorenz[min(len(lorenz) - 1, int(x * (len(lorenz) - 1)))]) * 100, 1) for x in lz_x]

# ---------------------------------------------------------------- cohort retention
first = df.groupby("customer")["month"].min().rename("cohort")
d2 = df[["customer", "month"]].drop_duplicates().join(first, on="customer")
d2["age"] = (d2["month"] - d2["cohort"]).apply(lambda x: x.n)
coh = d2.pivot_table(index="cohort", columns="age", values="customer", aggfunc="nunique")
coh = coh[coh.index < pd.Period("2011-12", "M")]
ret = (coh.div(coh[0], axis=0) * 100).round(1)
cohorts = ret.index.astype(str).tolist()[:12]
cohort_vals = [[None if (pd.isna(v) or (pd.Period(c) + int(a) >= pd.Period("2011-12", "M"))) else float(v) for a, v in zip(ret.columns[:12], row)] for c, row in zip(cohorts, ret.values[:12, :12])]

# ---------------------------------------------------------------- feature builder at a cutoff
END = df["date"].max().normalize() + pd.Timedelta(days=1)
TWO_YEARS = df["date"].min() < pd.Timestamp("2010-06-01")
HORIZON = 6 if TWO_YEARS else 3
CUT_TEST = END - pd.DateOffset(months=HORIZON)
CUT_TRAIN = CUT_TEST - pd.DateOffset(months=HORIZON)
def features(cut, horizon=HORIZON):
    cut = pd.Timestamp(cut); end = cut + pd.DateOffset(months=horizon)
    past, fut = df[df["date"] < cut], df[(df["date"] >= cut) & (df["date"] < end)]
    g = past.groupby("customer")
    f = pd.DataFrame({
        "recency": (cut - g["date"].max()).dt.days,
        "tenure": (cut - g["date"].min()).dt.days,
        "frequency": g["invoice"].nunique(),
        "monetary": g["revenue"].sum(),
        "aov": g["revenue"].sum() / g["invoice"].nunique(),
        "products": g["StockCode"].nunique(),
        "lines": g.size(),
        "rev_90d": past[past["date"] >= cut - pd.Timedelta(days=90)].groupby("customer")["revenue"].sum(),
        "orders_90d": past[past["date"] >= cut - pd.Timedelta(days=90)].groupby("customer")["invoice"].nunique(),
        "uk": g["country"].agg(lambda s: int((s == "United Kingdom").mean() > .5)),
    }).fillna(0)
    gaps = past.groupby(["customer", "invoice"])["date"].first().groupby("customer").apply(lambda s: s.sort_values().diff().dt.days.mean())
    f["mean_gap"] = gaps.reindex(f.index).fillna(f["tenure"])
    fr = fut.groupby("customer")["revenue"].sum()
    f["future_rev"] = fr.reindex(f.index).fillna(0)
    f["churn"] = (f["future_rev"] == 0).astype(int)
    return f
FEATS = ["recency", "tenure", "frequency", "monetary", "aov", "products", "lines", "rev_90d", "orders_90d", "uk", "mean_gap"]
train = features(CUT_TRAIN); test = features(CUT_TEST)

# ---------------------------------------------------------------- segmentation (on the test cutoff snapshot)
seg = test.copy()
X = np.log1p(seg[["recency", "frequency", "monetary"]]); X["recency"] = X["recency"]
Z = StandardScaler().fit_transform(X)
sil = {}
for k in range(3, 7):
    km = KMeans(k, n_init=20, random_state=SEED).fit(Z); sil[k] = float(silhouette_score(Z, km.labels_, sample_size=3000, random_state=SEED))
K = 4  # fixed for interpretability; silhouette scores are reported alongside
km = KMeans(K, n_init=20, random_state=SEED).fit(Z); seg["seg"] = km.labels_
prof = seg.groupby("seg").agg(n=("recency", "size"), recency=("recency", "median"), frequency=("frequency", "median"), monetary=("monetary", "median"),
                              future_rev=("future_rev", "sum"), churn=("churn", "mean"))
# name segments by their medians
order = prof.sort_values(["monetary", "frequency"], ascending=False).index.tolist()
names = {}
for s in order:
    r = prof.loc[s]
    if r["recency"] <= 60 and r["frequency"] >= 4: nm = "Champions"
    elif r["recency"] <= 30 and r["frequency"] <= 2: nm = "New or recent"
    elif r["recency"] <= 120 and r["frequency"] >= 2: nm = "Loyal regulars"
    elif r["recency"] > 180 and r["frequency"] <= 2: nm = "Lapsed one-timers"
    else: nm = "At risk"
    while nm in names.values(): nm += " (2)"
    names[s] = nm
prof["name"] = prof.index.map(names)
total_future = seg["future_rev"].sum()
segments = [{"id": int(s), "name": prof.loc[s, "name"], "customers": int(prof.loc[s, "n"]), "share": round(float(prof.loc[s, "n"] / len(seg) * 100), 1),
             "median_recency": int(prof.loc[s, "recency"]), "median_frequency": float(prof.loc[s, "frequency"]), "median_spend": round(float(prof.loc[s, "monetary"]), 0),
             "churn_next_6m": round(float(prof.loc[s, "churn"] * 100), 1), "future_rev_share": round(float(prof.loc[s, "future_rev"] / total_future * 100), 1)} for s in order]
samp = seg.sample(min(1800, len(seg)), random_state=SEED)
scatter = {"recency": samp["recency"].astype(int).tolist(), "frequency": samp["frequency"].astype(int).tolist(), "monetary": samp["monetary"].round(0).tolist(),
           "seg": samp["seg"].astype(int).tolist()}

# ---------------------------------------------------------------- churn model: train on cutoff 1, test on cutoff 2
ytr, yte = train["churn"], test["churn"]
lr = LogisticRegression(max_iter=3000).fit(StandardScaler().fit(np.log1p(train[FEATS].clip(lower=0))).transform(np.log1p(train[FEATS].clip(lower=0))), ytr)
sc = StandardScaler().fit(np.log1p(train[FEATS].clip(lower=0)))
p_lr = lr.predict_proba(sc.transform(np.log1p(test[FEATS].clip(lower=0))))[:, 1]
xc = XGBClassifier(n_estimators=400, learning_rate=.03, max_depth=4, subsample=.8, colsample_bytree=.8, random_state=SEED, n_jobs=-1).fit(train[FEATS], ytr)
p_x = xc.predict_proba(test[FEATS])[:, 1]
p_rec = test["recency"].rank(pct=True).values      # baseline: longer since last order = more likely to churn
churn = {"horizon": HORIZON, "train_cutoff": str(CUT_TRAIN.date()), "test_cutoff": str(CUT_TEST.date()), "train_customers": int(len(train)), "test_customers": int(len(test)), "train_churn_rate": round(float(ytr.mean() * 100), 1), "test_churn_rate": round(float(yte.mean() * 100), 1),
         "models": [{"model": n, "AUROC": round(float(roc_auc_score(yte, p)), 3), "PR_AUC": round(float(average_precision_score(yte, p)), 3)}
                    for n, p in [("Recency only (baseline)", p_rec), ("Logistic regression", p_lr), ("Gradient boosting (XGBoost)", p_x)]]}
fpr, tpr, _ = roc_curve(yte, p_lr); fx_, tx_, _ = roc_curve(yte, p_x); fb, tb, _ = roc_curve(yte, p_rec)
gx = np.linspace(0, 1, 51)
churn["roc"] = {"grid": gx.round(2).tolist(), "lr": np.interp(gx, fpr, tpr).round(3).tolist(), "xgb": np.interp(gx, fx_, tx_).round(3).tolist(), "recency": np.interp(gx, fb, tb).round(3).tolist()}
imp = pd.Series(xc.feature_importances_, index=FEATS).sort_values(ascending=False)
NICE = {"recency": "Days since last order", "tenure": "Days since first order", "frequency": "Number of orders", "monetary": "Total spend", "aov": "Average order value",
        "products": "Distinct products bought", "lines": "Order lines", "rev_90d": "Spend in last 90 days", "orders_90d": "Orders in last 90 days", "uk": "UK customer", "mean_gap": "Average days between orders"}
churn["importance"] = [{"feature": NICE[k], "value": round(float(v), 3)} for k, v in imp.items()]

# ---------------------------------------------------------------- value model: who will spend most in the next 6 months
xr = XGBRegressor(n_estimators=500, learning_rate=.03, max_depth=4, subsample=.8, colsample_bytree=.8, random_state=SEED, n_jobs=-1).fit(train[FEATS], np.log1p(train["future_rev"]))
pv = np.expm1(xr.predict(test[FEATS])).clip(min=0)
base = (test["monetary"] / (test["tenure"].clip(lower=30) / (30.4 * HORIZON))).values      # historical spend rate per horizon
fut = test["future_rev"].values
def capture(pred, q):
    k = int(len(pred) * q); idx = np.argsort(-pred)[:k]; return round(float(fut[idx].sum() / fut.sum() * 100), 1)
qs = [.05, .1, .2, .3, .5]
clv = {"horizon": HORIZON, "total_future_revenue": round(float(fut.sum()), 0),
       "capture": {"q": [int(q * 100) for q in qs], "model": [capture(pv, q) for q in qs], "baseline": [capture(base, q) for q in qs], "perfect": [capture(fut, q) for q in qs]},
       "spearman_model": round(float(spearmanr(pv, fut).correlation), 3), "spearman_baseline": round(float(spearmanr(base, fut).correlation), 3),
       "mae_model": round(float(mean_absolute_error(fut, pv)), 1), "mae_baseline": round(float(mean_absolute_error(fut, base)), 1)}

dump = lambda n, o: json.dump(o, open(os.path.join(OUT, n), "w"), indent=1, allow_nan=False)
dump("overview.json", {**overview, "cleaning": steps,
                       "monthly": {"month": monthly.index.astype(str).tolist(), "revenue": monthly["revenue"].round(0).tolist(), "customers": monthly["customers"].tolist(), "orders": monthly["orders"].tolist()},
                       "country_revenue": {"labels": top_c.index.tolist() + ["Other"], "revenue": top_c.round(0).tolist() + [round(float(other), 0)]},
                       "dowhour": {"rows": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], "cols": [f"{h}:00" for h in hours], "values": dh[hours].values.tolist()},
                       "lorenz": {"x": (lz_x * 100).round(0).tolist(), "y": lorenz_pts}})
dump("cohorts.json", {"cohorts": cohorts, "values": cohort_vals})
dump("segments.json", {"segments": segments, "silhouette": {str(k): round(v, 3) for k, v in sil.items()}, "k": K, "scatter": scatter, "snapshot": str(CUT_TEST.date()), "horizon": HORIZON})
dump("churn.json", churn); dump("clv.json", clv)
print(json.dumps(overview, indent=1)); print(steps); print(segments); print(churn["models"]); print(clv)
