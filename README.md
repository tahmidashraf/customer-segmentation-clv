# ShopLens: customer segments, churn and lifetime value from real retail data

**Live site:** https://tahmidashraf.github.io/customer-segmentation-clv/

ShopLens takes a year of real orders from a UK online gift retailer (December 2010 to December 2011) and turns them into retention cohorts, customer segments, a churn model and a lifetime-value ranking. The models are trained at one date and tested at a later one, the way they would be used in practice.

## Key findings

- **Revenue is concentrated.** 4,334 customers placed 18,402 orders worth £8.74M; the top 20% of customers brought in 74.6% of revenue.
- **Most new customers never come back.** The monthly retention cohorts show steep drop-off after the first order.
- **There are four segments.** K-means on log-scaled recency, frequency and spend (RFM) gives four groups, measured as of 10 September 2011:

| Segment | Share of customers | Churned in the next 3 months | Share of next 3 months' revenue |
|---|---|---|---|
| Champions | 13.5% | 6.4% | 55.0% |
| Loyal regulars | 30.9% | 32.5% | 21.9% |
| New or recent | 12.1% | 41.6% | 7.0% |
| At risk | 43.4% | 62.3% | 16.1% |

- **Churn: the simple model wins.** Each model was trained on customers as they stood on 10 June 2011 and tested on customers as they stood on 10 September 2011. "Churn" means no order in the next 3 months.

| Model | AUROC | PR-AUC |
|---|---|---|
| Recency only (baseline) | 0.684 | 0.591 |
| **Logistic regression** | **0.743** | **0.633** |
| XGBoost | 0.721 | 0.596 |

- **Lifetime value: past spending already does most of the work.** The top 20% of customers by predicted spend cover 61.4% of the next quarter's revenue. Ranking by past spend rate covers 61.3%. The rank correlation with actual spend is 0.49 for the model and 0.47 for the baseline. The small gain is itself worth knowing before building anything more complex.

## Method

1. **Clean the data.** The 541,909 raw lines go through these steps, each step counted on the site:
   - remove duplicate lines;
   - remove lines without a customer ID;
   - remove cancellations;
   - remove postage, fees and zero-price lines.

   That leaves 391,150 clean lines.
2. **Track cohorts.** Customers are grouped by the month of their first order and followed month by month.
3. **Segment customers.** K-means with four clusters, chosen for interpretability. Four clusters also had the best silhouette score among 3 to 6 (0.378).
4. **Backtest, not a random split.** Features use only history before a cutoff date, and the label comes from the 3 months after it.
5. **Compare with simple rules.** The churn model is compared with ranking by recency, and the value model with each customer's past spend rate.

## Customer Analytics: use it on your own transactions

**Tool:** https://tahmidashraf.github.io/customer-segmentation-clv/tool/

Upload transactions with a customer ID, a date and an amount (or quantity × price). You get:

- **The basics:** retention cohorts, revenue concentration and monthly revenue.
- **Segments:** k-means on log-scaled RFM, with the number of segments chosen by silhouette score, plus **HDBSCAN** to flag unusual big accounts.
- **Lifetime value:** **BG/NBD + Gamma-Gamma** models, fitted by maximum likelihood, first checked on a holdout period and then refitted to predict each customer's purchases, chance of still being active, and value for the next period.
- **Churn:** a **LightGBM churn model** backtested in time against a recency rule and BG/NBD.
- **Downloads:** a scored table of every customer (CSV) and a PDF report.

The tool says when a model is not trustworthy. On the sample data, BG/NBD under-predicts the Christmas quarter by about 25%, and its P(alive) cannot rank churn, so the churn risk falls back to LightGBM. Everything runs in Pyodide 0.29 in the browser.

## Run it

```bash
pip install -r requirements.txt
python scripts/analysis.py "<path to Online Retail.xlsx>"
```

The script also reads the two-year Online Retail II file. With two years of data, it switches to 6-month windows automatically.

## Data and licence

Online Retail, UCI Machine Learning Repository, licensed CC BY 4.0. Chen, D., Sain, S. L. and Guo, K. (2012), *Journal of Database Marketing and Customer Strategy Management* 19: 197–208. The raw data is not included in this repository.

Code: MIT licence.
