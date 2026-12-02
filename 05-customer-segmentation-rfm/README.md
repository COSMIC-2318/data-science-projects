# Customer Segmentation with RFM and KMeans

Grouping ~4,300 customers of a UK online gift shop by Recency, Frequency and Monetary value.
RFM values are log-transformed and scaled, then KMeans is run for k = 2 to 8 and compared on inertia, silhouette and Davies-Bouldin score.
The final segments are profiled by size and share of revenue.
Each segment gets a specific marketing action.

## Dataset
UCI Online Retail, 541,909 transactions from Dec 2010 to Dec 2011.
Download: https://archive.ics.uci.edu/dataset/352/online+retail
Put `Online Retail.xlsx` in this folder.

## How to run
```
pip install pandas scikit-learn matplotlib seaborn plotly openpyxl jupyter
jupyter notebook rfm_segmentation.ipynb
```
Reading the Excel file takes 1-2 minutes. The 3D plotly chart is interactive in Jupyter but does not render on GitHub.

## Approach
- Removed rows with no CustomerID, cancelled invoices, and zero or negative quantity/price
- Built RFM table per customer (snapshot = day after the last invoice)
- log + StandardScaler, because RFM is heavily skewed and KMeans is distance-based
- Compared k = 2 to 8, picked k = 4 as a balance between scores and business use
- Profiled segments: size, median R/F/M, share of revenue

No train/test split: this is unsupervised, so cluster quality is checked with silhouette and Davies-Bouldin instead.

## Results
541,909 rows loaded, 397,884 after cleaning, 4,338 customers.

| k | Inertia | Silhouette | Davies-Bouldin |
|---|---|---|---|
| 2 | 6481.2 | 0.433 | 0.892 |
| 3 | 4867.8 | 0.337 | 1.048 |
| 4 | 3938.5 | 0.337 | 1.010 |
| 5 | 3296.0 | 0.316 | 0.990 |
| 6 | 2855.0 | 0.313 | 1.013 |
| 7 | 2548.9 | 0.310 | 0.973 |
| 8 | 2336.8 | 0.301 | 0.994 |

| Segment | Customers | Median Recency | Median Frequency | Median Monetary | Revenue share |
|---|---|---|---|---|---|
| Champions | 716 | 8 days | 10 | £3,733.87 | 64.9% |
| Loyal | 1,173 | 56 days | 4 | £1,345.62 | 23.7% |
| Need attention | 837 | 17 days | 2 | £471.70 | 5.2% |
| Lost / low value | 1,612 | 177 days | 1 | £298.26 | 6.2% |

## Key findings
1. A small group of top customers brings in a large share of total revenue.
2. One segment bought regularly in the past but has gone quiet, so it is the best win-back target.
3. The low-value segment is large but adds little revenue.

## Limitations
- KMeans assumes round clusters of similar size, which customer data does not always have.
- Only one year of data, so seasonality (big Nov peak) affects recency.
