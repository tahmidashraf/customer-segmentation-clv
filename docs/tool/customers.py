"""ShopLens Customer Analytics: runs in the browser (Pyodide). Nothing is uploaded.

From a transactions file (customer, date, amount  or  quantity x price):
  cohorts, revenue concentration, RFM segments (k-means, k chosen by silhouette), unusual customers (HDBSCAN),
  BG/NBD + Gamma-Gamma customer lifetime value with a holdout check, and a LightGBM churn model backtested in time.
"""
import io, json, math, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try:
    import js
    def progress(m, p): js.jsProgress(m, p)
except Exception:
    def progress(m, p): pass
STORE = {}

def _read(b):
    raw = bytes(b)
    for enc in ("utf-8-sig", "latin-1"):
        try: txt = raw.decode(enc); break
        except UnicodeDecodeError: continue
    df = pd.read_csv(io.StringIO(txt), sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    return df

def _dates(s):
    s = s.astype(str)
    a = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=False); b = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True)
    def score(x):
        d = x.dropna().diff().dropna(); return (int(x.notna().sum()), float((d >= pd.Timedelta(0)).mean()) if len(d) else 0.0)
    return b if score(b) > score(a) else a

def inspect(args, b):
    df = _read(b); STORE["df"] = df
    if len(df) < 20: raise ValueError("The file has fewer than 20 rows.")
    low = {c: c.lower().replace(" ", "").replace("_", "") for c in df.columns}
    def pick(keys, cands):
        for c in cands:
            if any(k in low[c] for k in keys): return c
        return cands[0] if cands else None
    datec = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and _dates(df[c].head(300)).notna().mean() > .9]
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    idc = [c for c in df.columns if c not in datec and df[c].nunique() < .9 * len(df) and df[c].nunique() > 5]
    if not datec: raise ValueError("No date column found. Each row needs the date of the purchase.")
    return json.dumps({"rows": int(len(df)), "columns": list(df.columns), "preview": df.head(8).astype(str).values.tolist(), "dates": datec, "numeric": nums,
                       "guess": {"customer": pick(["customer", "client", "user", "member", "account", "buyer"], idc),
                                 "date": pick(["date", "time", "created", "ordered"], datec),
                                 "amount": pick(["amount", "revenue", "total", "sales", "value", "spend", "price"], nums) if not any("quant" in low[c] or low[c] == "qty" for c in nums) else None,
                                 "quantity": next((c for c in nums if "quant" in low[c] or low[c] == "qty"), None),
                                 "price": next((c for c in nums if "price" in low[c]), None),
                                 "order": next((c for c in df.columns if any(k in low[c] for k in ["invoice", "order", "transaction", "receipt"])), None)}})

# ------------------------------------------------------------------ BG/NBD and Gamma-Gamma (Fader, Hardie & Lee, 2005)
def _bgnbd_fit(x, tx, T):
    from scipy.optimize import minimize
    from scipy.special import gammaln
    def nll(lp):
        r, al, a, b = np.exp(lp)
        A1 = gammaln(r + x) - gammaln(r) + r * np.log(al)
        A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
        A3 = -(r + x) * np.log(al + T)
        A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-10)) - (r + x) * np.log(al + tx), -np.inf)
        return -np.sum(A1 + A2 + np.logaddexp(A3, A4)) + 1e-4 * np.sum(lp ** 2)
    best = None
    for start in ([0, np.log(max(T.mean(), 1)), 0, 0], [0, 0, 0.5, 1.0]):
        r_ = minimize(nll, np.array(start, float), method="L-BFGS-B", bounds=[(-6, 6), (-6, 9), (-6, 6), (-6, 6)])
        if best is None or r_.fun < best.fun: best = r_
    return np.exp(best.x)

def _bgnbd_predict(p, t, x, tx, T):
    from scipy.special import hyp2f1
    r, al, a, b = p
    palive_odds = np.where(x > 0, (a / np.maximum(b + x - 1, 1e-10)) * ((al + T) / (al + tx)) ** (r + x), 0.0)
    pa = 1 / (1 + palive_odds)
    z = t / (al + T + t)
    am1 = (a - 1) if abs(a - 1) > 1e-6 else 1e-6        # a < 1 is valid: then both factors are negative and the product is positive
    num = (a + b + x - 1) / am1 * (1 - ((al + T) / (al + T + t)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z))
    return np.nan_to_num(num / (1 + palive_odds)), pa

def _gg_fit(x, m):
    from scipy.optimize import minimize
    from scipy.special import gammaln
    def nll(lp):
        p, q, v = np.exp(lp)
        return -np.sum(gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(v) + (p * x - 1) * np.log(m) + p * x * np.log(x) - (p * x + q) * np.log(x * m + v)) + 1e-4 * np.sum(lp ** 2)
    r_ = minimize(nll, np.array([0.0, 1.0, np.log(np.mean(m))]), method="L-BFGS-B", bounds=[(-6, 6), (0.01, 8), (-6, 15)])
    return np.exp(r_.x)

def _rfm(tx_days, cut):
    g = tx_days.groupby("customer")
    f = pd.DataFrame({"first": g["day"].min(), "last": g["day"].max(), "n_days": g["day"].nunique(), "spend": g["revenue"].sum()})
    f["recency"] = (cut - f["last"]).dt.days; f["tenure"] = (cut - f["first"]).dt.days
    f["x"] = f["n_days"] - 1; f["tx"] = (f["last"] - f["first"]).dt.days / 7.0; f["T"] = f["tenure"] / 7.0
    rep = tx_days[tx_days["day"] > tx_days.groupby("customer")["day"].transform("min")]
    f["m_rep"] = rep.groupby("customer")["revenue"].mean().reindex(f.index)
    return f

def analyze(args, _):
    a = json.loads(args); df = STORE["df"]
    progress("Cleaning transactions", 5)
    d = pd.DataFrame({"customer": df[a["customer"]].astype(str).str.strip(), "date": _dates(df[a["date"]])})
    if a.get("amount"): d["revenue"] = pd.to_numeric(df[a["amount"]], errors="coerce")
    elif a.get("quantity") and a.get("price"): d["revenue"] = pd.to_numeric(df[a["quantity"]], errors="coerce") * pd.to_numeric(df[a["price"]], errors="coerce")
    else: raise ValueError("Choose an amount column, or both a quantity and a price column.")
    if a.get("order"): d["order"] = df[a["order"]].astype(str)
    n0 = len(d); steps = [{"step": "Rows in the file", "rows": n0}]
    d = d[d["customer"].notna() & ~d["customer"].isin(["", "nan", "None", "NaN"])]; steps.append({"step": "Rows with a customer ID", "rows": len(d)})
    d = d[d["date"].notna()]; steps.append({"step": "Rows with a readable date", "rows": len(d)})
    returns = float(-d.loc[d["revenue"] < 0, "revenue"].sum())
    if not (d["revenue"] > 0).any(): raise ValueError("No positive amounts were found. Check that the amount column holds sales values, not only refunds.")
    d = d[d["revenue"] > 0]; steps.append({"step": "Positive amounts (returns and zero lines removed)", "rows": len(d)})
    if d["customer"].nunique() < 30: raise ValueError(f"Only {d['customer'].nunique()} customers after cleaning. The analysis needs at least 30.")
    span_days = (d["date"].max() - d["date"].min()).days
    if span_days < 90: raise ValueError(f"The data covers only {span_days} days. Customer analytics needs at least three months.")
    end = d["date"].max().normalize() + pd.Timedelta(days=1)
    H = int(a.get("horizon_months") or (6 if span_days >= 700 else 3))
    d["day"] = d["date"].dt.normalize(); d["month"] = d["date"].dt.to_period("M")
    orders = d.groupby(["customer", "order"] if "order" in d else ["customer", "day"]).agg(revenue=("revenue", "sum"), date=("date", "min")).reset_index()
    tx_days = d.groupby(["customer", "day"])["revenue"].sum().reset_index()

    # ---------------- overview
    progress("Revenue, cohorts and concentration", 15)
    cust_rev = d.groupby("customer")["revenue"].sum().sort_values(ascending=False)
    lz = (cust_rev.cumsum() / cust_rev.sum()).values; gx = np.linspace(0, 1, 51)
    full_months = d["month"].unique(); last_m = d["month"].max()
    monthly = d.groupby("month").agg(revenue=("revenue", "sum"), customers=("customer", "nunique"))
    if (d.loc[d["month"] == last_m, "date"].max() - last_m.to_timestamp()).days < 20: monthly = monthly.iloc[:-1]
    first = d.groupby("customer")["month"].min().rename("cohort")
    d2 = d[["customer", "month"]].drop_duplicates().join(first, on="customer"); d2["age"] = (d2["month"] - d2["cohort"]).apply(lambda z: z.n)
    coh = d2.pivot_table(index="cohort", columns="age", values="customer", aggfunc="nunique").iloc[-12:, :12]
    ret = coh.div(coh[0], axis=0) * 100
    overview = {"customers": int(d["customer"].nunique()), "orders": int(len(orders)), "revenue": float(d["revenue"].sum()), "start": str(d["date"].min().date()), "end": str(d["date"].max().date()),
                "aov": float(orders["revenue"].mean()), "returns": returns, "top20_share": float(cust_rev.head(max(1, int(len(cust_rev) * .2))).sum() / cust_rev.sum() * 100),
                "repeat_share": float((d.groupby("customer")["day"].nunique() > 1).mean() * 100), "horizon_months": H, "cleaning": steps,
                "monthly": {"month": monthly.index.astype(str).tolist(), "revenue": monthly["revenue"].round(2).tolist(), "customers": monthly["customers"].tolist()},
                "lorenz": {"x": (gx * 100).round(0).tolist(), "y": [round(float(lz[min(len(lz) - 1, int(g * (len(lz) - 1)))]) * 100, 1) for g in gx]},
                "cohorts": {"rows": ret.index.astype(str).tolist(), "values": [[None if pd.isna(v) else round(float(v), 1) for v in r] for r in ret.values]}}

    # ---------------- segments (k-means on log RFM, k by silhouette) + unusual customers (HDBSCAN)
    progress("Segmenting customers", 30)
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans, HDBSCAN
    from sklearn.metrics import silhouette_score
    R = _rfm(tx_days, end)
    Z = StandardScaler().fit_transform(np.log1p(R[["recency", "n_days", "spend"]]))
    sil = {}
    for k in range(3, 7):
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(Z); sil[k] = float(silhouette_score(Z, lab, sample_size=min(4000, len(Z)), random_state=0))
    K = max(sil, key=sil.get); R["seg"] = KMeans(K, n_init=10, random_state=0).fit_predict(Z)
    prof = R.groupby("seg").agg(n=("recency", "size"), rec=("recency", "median"), freq=("n_days", "median"), spend=("spend", "median"), rev=("spend", "sum"))
    names, used = {}, set()
    for s in prof.sort_values("spend", ascending=False).index:
        r = prof.loc[s]
        nm = ("Champions" if r.rec <= 45 and r.freq >= 4 else "New or recent" if r.rec <= 45 and r.freq <= 2 else "Loyal regulars" if r.rec <= 120 and r.freq >= 2
              else "Lapsed one-timers" if r.rec > 180 and r.freq <= 1 else "At risk")
        base, i = nm, 2
        while nm in used: nm = f"{base} ({i})"; i += 1
        used.add(nm); names[s] = nm
    R["segment"] = R["seg"].map(names)
    hd = HDBSCAN(min_cluster_size=max(15, len(Z) // 50)).fit(Z) if len(Z) <= 20000 else None
    R["unusual"] = (hd.labels_ == -1) if hd is not None else False
    # unusual = outlier AND in the top spend decile, so the list is about big accounts rather than noise
    R["unusual"] = R["unusual"] & (R["spend"] >= R["spend"].quantile(.9))

    # ---------------- BG/NBD + Gamma-Gamma: holdout check, then full fit
    progress("Fitting BG/NBD on the calibration period", 45)
    cal_end = end - pd.DateOffset(months=H); hold = tx_days[tx_days["day"] >= cal_end]
    calc = _rfm(tx_days[tx_days["day"] < cal_end], cal_end)
    clv_check = None
    if len(calc) >= 30 and calc["x"].sum() > 10:
        pc = _bgnbd_fit(calc["x"].values, calc["tx"].values, calc["T"].values)
        weeks = (end - cal_end).days / 7.0
        exp_c, _ = _bgnbd_predict(pc, weeks, calc["x"].values, calc["tx"].values, calc["T"].values)
        act = hold.groupby("customer")["day"].nunique().reindex(calc.index).fillna(0).values
        from scipy.stats import spearmanr
        bins = np.minimum(calc["x"].values, 7)
        by = pd.DataFrame({"b": bins, "pred": exp_c, "act": act}).groupby("b").mean()
        clv_check = {"predicted_total": float(exp_c.sum()), "actual_total": float(act.sum()), "mae": float(np.mean(np.abs(exp_c - act))), "spearman": float(spearmanr(exp_c, act).correlation),
                     "naive_mae": float(np.mean(np.abs(calc["x"].values / np.maximum(calc["T"].values, 1) * weeks - act))), "by_freq": {"x": [str(int(i)) + ("+" if i == 7 else "") for i in by.index], "pred": by["pred"].round(3).tolist(), "act": by["act"].round(3).tolist()},
                     "cal_end": str(cal_end.date()), "weeks": weeks, "customers": int(len(calc))}
    progress("Fitting lifetime-value models on all data", 60)
    p = _bgnbd_fit(R["x"].values, R["tx"].values, R["T"].values)
    weeks_f = H * 30.44 / 7
    R["exp_purchases"], R["p_alive"] = _bgnbd_predict(p, weeks_f, R["x"].values, R["tx"].values, R["T"].values)
    rep = R[(R["x"] > 0) & R["m_rep"].notna() & (R["m_rep"] > 0)]
    if len(rep) >= 20:
        gp, gq, gv = _gg_fit(rep["x"].values, rep["m_rep"].values)
        pop = gp * gv / max(gq - 1, 1e-6) if gq > 1 else rep["m_rep"].mean()
        R["exp_value"] = np.where((R["x"] > 0) & R["m_rep"].notna(), gp * (gv + R["x"] * R["m_rep"].fillna(0)) / np.maximum(gp * R["x"] + gq - 1, 1e-6), pop)
    else:
        R["exp_value"] = R["spend"] / R["n_days"]
    R["clv"] = R["exp_purchases"] * R["exp_value"]

    # ---------------- LightGBM churn, backtested in time
    progress("Backtesting a LightGBM churn model", 75)
    churn = None
    def feats(cut):
        past = tx_days[tx_days["day"] < cut]; fut = tx_days[(tx_days["day"] >= cut) & (tx_days["day"] < cut + pd.DateOffset(months=H))]
        f = _rfm(past, cut)
        last90 = past[past["day"] >= cut - pd.Timedelta(days=90)].groupby("customer")
        f["spend90"] = last90["revenue"].sum().reindex(f.index).fillna(0); f["days90"] = last90["day"].nunique().reindex(f.index).fillna(0)
        f["aov"] = f["spend"] / f["n_days"]; f["gap"] = (f["tenure"] / f["n_days"]).where(f["n_days"] > 1, f["tenure"])
        f["churn"] = (~f.index.isin(fut["customer"].unique())).astype(int)
        return f
    t_cut = end - pd.DateOffset(months=H); tr_cut = t_cut - pd.DateOffset(months=H)
    if (tr_cut - d["date"].min()).days >= 60:
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
        FE = ["recency", "tenure", "n_days", "spend", "spend90", "days90", "aov", "gap"]
        tr, te = feats(tr_cut), feats(t_cut)
        if tr["churn"].nunique() == 2 and te["churn"].nunique() == 2 and len(tr) >= 50:
            m = lgb.LGBMClassifier(n_estimators=250, learning_rate=.05, num_leaves=15, min_child_samples=20, verbose=-1, n_jobs=1).fit(tr[FE], tr["churn"])
            pl = m.predict_proba(te[FE])[:, 1]
            pte = _bgnbd_fit(te["x"].values, te["tx"].values, te["T"].values)
            _, pa = _bgnbd_predict(pte, 1.0, te["x"].values, te["tx"].values, te["T"].values)
            churn = {"train_cutoff": str(tr_cut.date()), "test_cutoff": str(t_cut.date()), "test_customers": int(len(te)), "churn_rate": float(te["churn"].mean() * 100),
                     "models": [{"model": "Recency only", "AUROC": float(roc_auc_score(te["churn"], te["recency"]))},
                                {"model": "BG/NBD (1 − P(alive))", "AUROC": float(roc_auc_score(te["churn"], 1 - pa))},
                                {"model": "LightGBM", "AUROC": float(roc_auc_score(te["churn"], pl))}]}
            full = feats(end); full["churn"] = 0
            R["churn_risk"] = m.predict_proba(full.reindex(R.index)[FE])[:, 1]
    if "churn_risk" not in R: R["churn_risk"] = 1 - R["p_alive"]

    # ---------------- outputs
    progress("Preparing results", 92)
    segs = []
    for s in prof.sort_values("spend", ascending=False).index:
        g = R[R["seg"] == s]
        segs.append({"name": names[s], "customers": int(len(g)), "share": float(len(g) / len(R) * 100), "median_recency": int(g["recency"].median()), "median_orders": float(g["n_days"].median()),
                     "median_spend": float(g["spend"].median()), "revenue_share": float(g["spend"].sum() / R["spend"].sum() * 100), "p_alive": float(g["p_alive"].mean() * 100),
                     "clv_share": float(g["clv"].sum() / max(R["clv"].sum(), 1e-9) * 100), "churn_risk": float(g["churn_risk"].mean() * 100)})
    samp = R.sample(min(1500, len(R)), random_state=0)
    STORE["R"] = R
    top = R.sort_values("clv", ascending=False).head(15)
    out = {"overview": overview, "segments": segs, "silhouette": sil, "k": K, "clv_check": clv_check, "churn": churn, "horizon_months": H,
           "bgnbd": [float(v) for v in p], "unusual": int(R["unusual"].sum()), "palive_uninformative": bool(R["p_alive"].mean() > .97),
           "total_clv": float(R["clv"].sum()), "expected_active": float(R["p_alive"].sum()),
           "scatter": {"recency": samp["recency"].tolist(), "spend": samp["spend"].round(2).tolist(), "seg": samp["segment"].tolist(), "unusual": samp["unusual"].astype(int).tolist()},
           "top": [{"customer": i, "segment": r.segment, "spend": float(r.spend), "orders": int(r.n_days), "p_alive": float(r.p_alive), "clv": float(r.clv)} for i, r in top.iterrows()]}
    progress("Done", 100)
    return json.dumps(out)

def table(args, _):
    R = STORE["R"]
    cols = ["segment", "recency", "n_days", "spend", "p_alive", "exp_purchases", "exp_value", "clv", "churn_risk", "unusual"]
    t = R[cols].copy(); t.insert(0, "customer", R.index)
    t = t.rename(columns={"recency": "days_since_last_purchase", "n_days": "purchase_days", "spend": "total_spend", "exp_purchases": "expected_purchases_next_period",
                          "exp_value": "expected_order_value", "clv": "predicted_value_next_period"})
    return json.dumps({"csv": t.round(4).to_csv(index=False)})
