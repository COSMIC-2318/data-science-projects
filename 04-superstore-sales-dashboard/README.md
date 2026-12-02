# Superstore Sales Dashboard

Interactive Streamlit dashboard for a US retail store's sales and profit (2014-2017).
Filters by year, region and category update the KPIs, monthly trend, profit by sub-category and discount impact.
Built to answer one question: where is the store making money and where is it losing it?
Single `app.py` file, deployable for free on Streamlit Community Cloud.

## Dataset
Sample Superstore, ~9,994 order lines.
Download: https://www.kaggle.com/datasets/vivek468/superstore-dataset-final
Rename `Sample - Superstore.csv` to `superstore.csv` and put it in this folder.

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
1. Push this folder (with `superstore.csv`) to a GitHub repo.
2. Go to https://share.streamlit.io, choose the repo and set the main file to `app.py`.

Live demo:

## What the dashboard shows
- KPIs: total sales, total profit, profit margin, number of orders
- Monthly sales and profit trend
- Profit by sub-category (green = profit, red = loss)
- Average profit margin at each discount level
- Sales by region and customer segment
- 10 states with the lowest profit
- Top 10 products by sales, and a download button for the filtered data

## Results (all filters selected, from a local run)
| Total sales | Total profit | Profit margin | Orders |
|---|---|---|---|
| $2,297,201 | $286,397 | 12.5% | 5,009 |

## Key findings
1. Tables, bookcases and supplies lose money overall even though tables have high sales (Tables: $206,966 sales, -$17,725 profit; Bookcases -$3,473; Supplies -$1,189).
2. Orders with discounts above 20% are, on average, sold at a loss (average margin 17.7% at 20% discount, -11.5% at 30%, -54.9% at 50%).
3. A few states have large losses, mostly linked to heavy discounting: Texas -$25,729, Ohio -$16,971, Pennsylvania -$15,560, Illinois -$12,608.

## Limitations
- Sample dataset, no cost or returns data, so profit is taken as given.
