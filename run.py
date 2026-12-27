"""
Customer lifetime value for a UK online retailer.

RFM segmentation, then a BG/NBD purchase model and a Gamma-Gamma spend model,
both written from scratch with scipy, validated on a hold-out period and used
to rank customers by expected 12-month value.

Usage:
    python run.py --data path/to/online_retail.parquet   (or the UCI .xlsx)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1
from scipy.stats import spearmanr

OUT = Path(__file__).parent / "reports"
FIG = OUT / "figures"
CAL_END = pd.Timestamp("2011-07-01")      # calibration: Dec 2010 - Jun 2011
DATA_END = pd.Timestamp("2011-12-10")     # hold-out:    Jul 2011 - 9 Dec 2011

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
BLUE, ORANGE, GREY = "#2563eb", "#f97316", "#9ca3af"


# --------------------------------------------------------------------------- data
def load(path):
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_excel(p)
    df = df.dropna(subset=["CustomerID"])
    df = df[df.UnitPrice > 0]
    df["CustomerID"] = df.CustomerID.astype(int)
    df["Revenue"] = df.Quantity * df.UnitPrice
    df["Date"] = df.InvoiceDate.dt.normalize()
    # Net cancellations against orders on the same customer-day, so an order that
    # was keyed in error and cancelled the same day does not count as a purchase.
    daily = df.groupby(["CustomerID", "Date"], as_index=False).Revenue.sum()
    daily = daily[daily.Revenue > 0]
    return df, daily


# --------------------------------------------------------------------------- RFM
def rfm(daily, asof):
    g = daily.groupby("CustomerID").agg(last=("Date", "max"), F=("Date", "count"),
                                        M=("Revenue", "sum"))
    g["R"] = (asof - g["last"]).dt.days
    g["r"] = pd.qcut(g.R.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    g["f"] = pd.qcut(g.F.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    g["m"] = pd.qcut(g.M.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    fm = (g.f + g.m) / 2

    def seg(r, fm):
        if r >= 4 and fm >= 4: return "Champions"
        if r >= 3 and fm >= 3: return "Loyal"
        if r >= 4 and fm < 2:  return "New / promising"
        if r >= 3:             return "Needs attention"
        if fm >= 3:            return "At risk (high value)"
        return "Hibernating"
    g["segment"] = [seg(a, b) for a, b in zip(g.r, fm)]
    return g


# --------------------------------------------------------------------------- BG/NBD
def summary(daily, start, end):
    """frequency x (repeat days), recency t_x and age T, in weeks."""
    d = daily[(daily.Date >= start) & (daily.Date < end)]
    g = d.groupby("CustomerID").agg(first=("Date", "min"), last=("Date", "max"),
                                    n=("Date", "count"), rev=("Revenue", "sum"))
    out = pd.DataFrame(index=g.index)
    out["x"] = g.n - 1
    out["t_x"] = (g["last"] - g["first"]).dt.days / 7
    out["T"] = (end - pd.Timedelta(days=1) - g["first"]).dt.days / 7
    # Gamma-Gamma uses the average value of repeat transactions only
    first_rev = d.sort_values("Date").groupby("CustomerID").Revenue.first()
    out["mbar"] = np.where(out.x > 0, (g.rev - first_rev) / out.x.replace(0, np.nan), 0)
    out["first"] = g["first"]
    return out


def bgnbd_ll(params, x, tx, T):
    r, alpha, a, b = np.exp(params)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    A3 = -(r + x) * np.log(alpha + T)
    A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-10))
                  - (r + x) * np.log(alpha + tx), -np.inf)
    return -np.sum(A1 + A2 + np.logaddexp(A3, A4))


def fit_bgnbd(s):
    res = minimize(bgnbd_ll, np.log([0.5, 5, 0.5, 2]), args=(s.x.values, s.t_x.values, s["T"].values),
                   method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-8})
    return dict(zip(["r", "alpha", "a", "b"], np.exp(res.x)))


def p_alive(p, x, tx, T):
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    ratio = np.where(x > 0, a / (b + x - 1) * ((alpha + T) / (alpha + tx)) ** (r + x), 0)
    return 1 / (1 + ratio)


def expected_cond(p, t, x, tx, T):
    """Expected purchases in the next t weeks for a customer with history (x, t_x, T)."""
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    z = t / (alpha + T + t)
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x)
                                       * hyp2f1(r + x, b + x, a + b + x - 1, z))
    den = 1 + np.where(x > 0, a / (b + x - 1) * ((alpha + T) / (alpha + tx)) ** (r + x), 0)
    return num / den


def expected_uncond(p, t):
    """Expected repeat purchases in (0, t] for a newly acquired customer."""
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    t = np.asarray(t, dtype=float)
    return (a + b - 1) / (a - 1) * (1 - (alpha / (alpha + t)) ** r
                                    * hyp2f1(r, b, a + b - 1, t / (alpha + t)))


# --------------------------------------------------------------------------- Gamma-Gamma
def gg_ll(params, x, m):
    p, q, g = np.exp(params)
    return -np.sum(gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(g)
                   + (p * x - 1) * np.log(m) + p * x * np.log(x) - (p * x + q) * np.log(g + x * m))


def fit_gg(s):
    r = s[(s.x > 0) & (s.mbar > 0)]
    res = minimize(gg_ll, np.log([2, 3, 300]), args=(r.x.values, r.mbar.values),
                   method="Nelder-Mead", options={"maxiter": 20000})
    return dict(zip(["p", "q", "gamma"], np.exp(res.x)))


def expected_spend(gp, x, m, pop_mean):
    p, q, g = gp["p"], gp["q"], gp["gamma"]
    return np.where(x > 0, (g + x * m) * p / (p * x + q - 1), pop_mean)


# --------------------------------------------------------------------------- main
def main(path):
    FIG.mkdir(parents=True, exist_ok=True)
    raw, daily = load(path)
    res = {"lines": int(len(raw)), "customers": int(daily.CustomerID.nunique()),
           "purchase_days": int(len(daily))}

    # ---------- RFM on the full year
    seg = rfm(daily, DATA_END)
    order = ["Champions", "Loyal", "New / promising", "Needs attention",
             "At risk (high value)", "Hibernating"]
    st = seg.groupby("segment").agg(customers=("M", "size"), revenue=("M", "sum"),
                                    recency_days=("R", "median"), purchases=("F", "median"))
    st = st.reindex(order)
    st["cust_share"] = st.customers / st.customers.sum()
    st["rev_share"] = st.revenue / st.revenue.sum()
    st.round(3).to_csv(OUT / "rfm_segments.csv")
    res["rfm"] = st[["customers", "cust_share", "rev_share"]].round(3).to_dict("index")

    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(order))
    ax.barh(y + 0.2, st.cust_share * 100, 0.4, color=GREY, label="% of customers")
    ax.barh(y - 0.2, st.rev_share * 100, 0.4, color=BLUE, label="% of revenue")
    ax.set_yticks(y, order); ax.invert_yaxis(); ax.set_xlabel("%")
    ax.set_title("RFM segments: share of customers vs share of revenue")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "rfm_segments.png"); plt.close(fig)

    # ---------- BG/NBD on calibration, test on hold-out
    cal = summary(daily, daily.Date.min(), CAL_END)
    hold_weeks = (DATA_END - CAL_END).days / 7
    hold = daily[(daily.Date >= CAL_END) & (daily.Date < DATA_END)].groupby("CustomerID").size()
    cal["actual"] = hold.reindex(cal.index).fillna(0)
    bp = fit_bgnbd(cal)
    cal["pred"] = expected_cond(bp, hold_weeks, cal.x.values, cal.t_x.values, cal["T"].values)
    cal["naive"] = cal.x / cal["T"].clip(lower=1) * hold_weeks          # past rate carried forward
    cal["palive"] = p_alive(bp, cal.x.values, cal.t_x.values, cal["T"].values)

    mae = lambda c: float(np.mean(np.abs(cal[c] - cal.actual)))
    top = cal.actual.sum()
    def capture(c):  # share of hold-out purchases made by the model's top 20%
        k = int(len(cal) * 0.2)
        return float(cal.nlargest(k, c).actual.sum() / top)
    res["bgnbd"] = {k: round(v, 4) for k, v in bp.items()}
    res["holdout"] = {
        "cal_customers": int(len(cal)), "hold_weeks": round(hold_weeks, 1),
        "actual_total": int(top), "pred_total": round(float(cal.pred.sum()), 0),
        "naive_total": round(float(cal.naive.sum()), 0),
        "mae_model": round(mae("pred"), 3), "mae_naive": round(mae("naive"), 3),
        "spearman_model": round(float(spearmanr(cal.pred, cal.actual)[0]), 3),
        "spearman_naive": round(float(spearmanr(cal.naive, cal.actual)[0]), 3),
        "top20_capture_model": round(capture("pred"), 3),
        "top20_capture_naive": round(capture("naive"), 3),
        "share_zero_actual": round(float((cal.actual == 0).mean()), 3),
    }

    # calibration chart by calibration frequency
    b = cal.assign(xb=cal.x.clip(upper=7)).groupby("xb")[["actual", "pred", "naive"]].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(b.index, b.actual, "o-", color="black", label="Actual")
    ax.plot(b.index, b.pred, "s--", color=BLUE, label="BG/NBD")
    ax.plot(b.index, b.naive, "^:", color=ORANGE, label="Past rate carried forward")
    ax.set_xticks(b.index, [str(i) for i in b.index[:-1]] + ["7+"])
    ax.set_xlabel("Repeat purchase days in calibration (Dec 2010 - Jun 2011)")
    ax.set_ylabel("Avg purchase days in hold-out")
    ax.set_title(f"Hold-out check: next {hold_weeks:.0f} weeks (Jul - Dec 2011)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "holdout_by_frequency.png"); plt.close(fig)

    # weekly cumulative tracking, calibration + hold-out
    start = daily.Date.min()
    weeks = np.arange(1, int((DATA_END - start).days / 7) + 1)
    birth = ((cal["first"] - start).dt.days / 7).values
    exp_cum = np.array([expected_uncond(bp, np.clip(w - birth, 0, None)).sum() for w in weeks])
    rep = daily[daily.CustomerID.isin(cal.index)].copy()
    rep["first"] = rep.CustomerID.map(cal["first"])
    rep = rep[rep.Date > rep["first"]]
    wk = ((rep.Date - start).dt.days // 7 + 1).value_counts().sort_index()
    act_cum = wk.reindex(weeks, fill_value=0).cumsum().values
    cal_wk = (CAL_END - start).days / 7
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(weeks, act_cum, color="black", label="Actual repeat purchases")
    ax.plot(weeks, exp_cum, "--", color=BLUE, label="BG/NBD expected")
    ax.axvline(cal_wk, color=GREY, ls=":"); ax.text(cal_wk + 0.5, act_cum.max() * 0.05, "hold-out →", color="#555")
    ax.set_xlabel("Week since 1 Dec 2010"); ax.set_ylabel("Cumulative repeat purchase days")
    ax.set_title("Cumulative tracking: the model follows the calibration cohort")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "cumulative_tracking.png"); plt.close(fig)
    res["holdout"]["cum_actual_end"] = int(act_cum[-1]); res["holdout"]["cum_pred_end"] = int(exp_cum[-1])

    # ---------- refit on the full year and score 12-month CLV
    full = summary(daily, daily.Date.min(), DATA_END)
    fp = fit_bgnbd(full)
    gp = fit_gg(full)
    rep_mean = float(full.loc[full.x > 0, "mbar"].mean())
    full["exp_purch_52w"] = expected_cond(fp, 52, full.x.values, full.t_x.values, full["T"].values)
    full["exp_spend"] = expected_spend(gp, full.x.values, full.mbar.values, rep_mean)
    full["clv_12m"] = full.exp_purch_52w * full.exp_spend
    full["palive"] = p_alive(fp, full.x.values, full.t_x.values, full["T"].values)
    full = full.join(seg[["segment", "M"]])
    full.drop(columns="first").sort_values("clv_12m", ascending=False).round(3) \
        .to_csv(OUT / "customer_clv.csv")

    s = full.clv_12m.sort_values(ascending=False)
    n = len(s)
    res["clv"] = {
        "bgnbd_full": {k: round(v, 4) for k, v in fp.items()},
        "gamma_gamma": {k: round(v, 4) for k, v in gp.items()},
        "total_12m": round(float(s.sum()), 0),
        "median": round(float(s.median()), 1),
        "top10_share": round(float(s.iloc[: n // 10].sum() / s.sum()), 3),
        "top20_share": round(float(s.iloc[: n // 5].sum() / s.sum()), 3),
        "bottom50_share": round(float(s.iloc[n // 2:].sum() / s.sum()), 3),
    }
    # value by RFM segment
    vs = full.groupby("segment").agg(customers=("clv_12m", "size"), clv_total=("clv_12m", "sum"),
                                     clv_median=("clv_12m", "median"), past_revenue=("M", "sum"))
    vs = vs.reindex(order); vs["clv_share"] = vs.clv_total / vs.clv_total.sum()
    vs.round(3).to_csv(OUT / "clv_by_segment.csv")
    res["clv_by_segment"] = vs[["clv_share", "clv_median"]].round(3).to_dict("index")

    # Lorenz curve of future value
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cum = np.r_[0, s.cumsum().values / s.sum()]
    xs = np.linspace(0, 1, len(cum))
    ax.plot(xs * 100, cum * 100, color=BLUE, lw=2)
    ax.plot([0, 100], [0, 100], color=GREY, ls=":")
    ax.scatter([20], [res["clv"]["top20_share"] * 100], color=ORANGE, zorder=3)
    ax.annotate(f"Top 20% = {res['clv']['top20_share']:.0%} of\nexpected 12-month value",
                (20, res["clv"]["top20_share"] * 100), xytext=(35, 55), arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("% of customers (ranked by predicted CLV)"); ax.set_ylabel("% of predicted 12-month value")
    ax.set_title("Where next year's revenue is expected to come from")
    fig.tight_layout(); fig.savefig(FIG / "clv_concentration.png"); plt.close(fig)

    # ---------- do quiet customers come back? (calibration customers, hold-out behaviour)
    cal["since"] = cal["T"] - cal.t_x
    groups = [("Repeat buyers, last seen < 4 weeks ago", (cal.x > 0) & (cal.since < 4)),
              ("Repeat buyers, 4-12 weeks", (cal.x > 0) & cal.since.between(4, 12, inclusive="left")),
              ("Repeat buyers, 12-20 weeks", (cal.x > 0) & cal.since.between(12, 20, inclusive="left")),
              ("Repeat buyers, 20+ weeks", (cal.x > 0) & (cal.since >= 20)),
              ("One-time buyers, bought < 8 weeks ago", (cal.x == 0) & (cal["T"] < 8)),
              ("One-time buyers, 8-16 weeks ago", (cal.x == 0) & cal["T"].between(8, 16, inclusive="left")),
              ("One-time buyers, 16+ weeks ago", (cal.x == 0) & (cal["T"] >= 16))]
    cb = pd.DataFrame([{"group": g, "customers": int(m.sum()),
                        "came_back": round(float((cal.actual[m] > 0).mean()), 3),
                        "actual_purchases": int(cal.actual[m].sum()),
                        "model_predicted": round(float(cal.pred[m].sum()), 0),
                        "run_rate_predicted": round(float(cal.naive[m].sum()), 0)} for g, m in groups])
    cb.to_csv(OUT / "comeback_by_recency.csv", index=False)
    res["comeback"] = cb.to_dict("records")
    one = cal.x == 0
    res["one_time_buyers"] = {"customers": int(one.sum()), "came_back": round(float((cal.actual[one] > 0).mean()), 3),
                              "actual_purchases": int(cal.actual[one].sum()),
                              "model_predicted": round(float(cal.pred[one].sum()), 0),
                              "run_rate_predicted": 0}
    res["holdout"]["dropout_prob_per_purchase"] = round(bp["a"] / (bp["a"] + bp["b"]), 6)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    yy = np.arange(len(cb))
    ax.barh(yy, cb.came_back * 100, color=[BLUE] * 4 + [ORANGE] * 3)
    for i, v in enumerate(cb.came_back):
        ax.text(v * 100 + 1, i, f"{v:.0%}", va="center", fontsize=9)
    ax.set_yticks(yy, cb.group, fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 105)
    ax.set_xlabel(f"% who bought again in the next {hold_weeks:.0f} weeks (Jul - Dec 2011)")
    ax.set_title("Quiet is not lost: who bought again, by time since last purchase")
    fig.tight_layout(); fig.savefig(FIG / "comeback_by_recency.png"); plt.close(fig)

    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    main(ap.parse_args().data)
