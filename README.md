# Customer Lifetime Value: Who Is Worth What, and Who Is Really Lost?

A UK online gift wholesaler's full year of transactions (Dec 2010 to Dec 2011, 4,334 customers), turned into
a forward-looking value for every customer:

1. **RFM segmentation**, the quick view most marketing teams start with
2. **BG/NBD purchase model** and **Gamma-Gamma spend model**, written from scratch in SciPy (no CLV library),
   to predict how often each customer will buy next year and how much they will spend
3. **A proper hold-out test**: fit on Dec 2010 to Jun 2011, then predict Jul to Dec 2011 and compare with what happened
4. **A 12-month CLV for every customer**, plus what that means for retention budgets

**Data:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (541,909 invoice lines).
**Stack:** Python · pandas · NumPy · SciPy (maximum likelihood, hypergeometric functions) · matplotlib

---

## Headline: quiet is not the same as lost

RFM scoring labels a customer who has not bought for months as "hibernating" or "at risk". The hold-out shows
how misleading that can be:

![Comeback](reports/figures/comeback_by_recency.png)

| Customer group at 30 Jun 2011 | Customers | Bought again in next 23 weeks |
|---|---:|---:|
| Repeat buyers, last seen < 4 weeks ago | 732 | 88% |
| Repeat buyers, last seen 20+ weeks ago | 71 | **49%** |
| One-time buyers, bought 16+ weeks ago | 611 | **46%** |
| **All one-time buyers** | **1,416** | **50%** |

- **Half the customers who looked lost came back.** Writing them off, or spending heavily to "win them back"
  when they would have returned anyway, both waste money.
- **A simple run-rate forecast says one-time buyers are worth nothing.** They made **1,360 purchases** in the hold-out.
  The BG/NBD model predicted **1,206**; the run-rate predicted **0**.
- **The model's verdict on churn is striking:** fitted by maximum likelihood, the probability of a customer dropping
  out after a purchase is effectively **zero**. I checked this with a second model (Pareto/NBD, where customers can
  drop out at any time) and it agrees. For this wholesale business, silent customers mostly buy rarely rather than
  leave, and the variation between customers' buying rates explains the silence.

---

## RFM: the starting point

![RFM](reports/figures/rfm_segments.png)

| Segment | % of customers | % of last year's revenue |
|---|---:|---:|
| Champions | 22.8% | **67.7%** |
| Loyal | 18.8% | 14.8% |
| New / promising | 4.0% | 0.4% |
| Needs attention | 14.4% | 2.7% |
| At risk (high value) | 12.7% | 9.7% |
| Hibernating | 27.3% | 4.6% |

RFM is useful for describing the base, but it looks backwards and has no notion of probability. That is the gap
the probabilistic models fill.

---

## How well does the model predict? (hold-out, Jul to Dec 2011)

| | BG/NBD | Run-rate (past rate × 23 weeks) | Actual |
|---|---:|---:|---:|
| Total purchase days | **5,545** | 5,066 | 6,372 |
| Mean absolute error per customer | **1.36** | 1.40 | |
| Share of hold-out purchases made by the predicted top 20% | 51.7% | 51.5% | |

![Hold-out by frequency](reports/figures/holdout_by_frequency.png)

![Cumulative tracking](reports/figures/cumulative_tracking.png)

Honest reading:
- **Better totals, similar ranking.** The model gets closer to the true total (−13% vs −20% for the run-rate) and
  handles new and one-time customers far better, but for ranking established customers it is no better than their
  past rate.
- **Both under-predict because of Christmas.** The hold-out runs into the retailer's autumn peak, and neither
  approach knows about seasonality. The cumulative chart shows the gap widening from around week 45. A production version
  would add a seasonal adjustment or fit on a full year.

---

## 12-month customer lifetime value

Refitting both models on the full year gives each customer an expected number of purchases in the next 52 weeks
(BG/NBD) and an expected order value (Gamma-Gamma, which shrinks small-sample averages towards the population mean).

![Concentration](reports/figures/clv_concentration.png)

- **Predicted revenue for the next 12 months: £8.9m** from existing customers (last year: £8.5m).
- **The top 10% of customers hold 49% of expected future value; the top 20% hold 62%.** The bottom half holds 16%.
- **"At risk" and "Hibernating" customers still carry 14.5% of expected value** (£1.3m), more than their 14.3% share
  of last year's revenue, because many of them will come back.
- Gamma-Gamma assumes order value and order frequency are independent; their correlation here is 0.17, low enough
  to use.

Every customer's score is in [`reports/customer_clv.csv`](reports/customer_clv.csv).

### What I would do with it
- **Protect the top 20%** with account management: they are 62% of next year's revenue.
- **Do not pay to "win back" quiet customers by default.** Half return unprompted. Test it first: hold out a random
  control group from any win-back campaign and measure the incremental return.
- **Judge acquisition by CLV, not first order.** A one-time buyer is worth roughly one more purchase in the next half-year.

---

## Method notes
- **Cleaning:** removed lines with no customer ID or zero price, then netted cancellations against orders on the same
  customer-day, so mistaken orders cancelled the same day (including one of 80,995 units) do not count as purchases.
  A "purchase" is a customer-day with positive net spend.
- **BG/NBD** (Fader, Hardie & Lee, 2005): log-likelihood written out in full and maximised with Nelder-Mead on log
  parameters. Conditional expectations use the Gauss hypergeometric function `scipy.special.hyp2f1`.
- **Gamma-Gamma** (Fader, Hardie & Lee, 2005): fitted on the average value of repeat purchases.
- Time unit is weeks; calibration ends 30 Jun 2011; the hold-out is 23 weeks.

## Run it
```bash
pip install -r requirements.txt
python run.py --data "Online Retail.xlsx"
```
Outputs go to `reports/` (tables, `results.json`) and `reports/figures/`.
