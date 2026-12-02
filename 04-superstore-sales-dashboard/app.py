# Superstore sales dashboard
# run: streamlit run app.py

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Superstore Sales Dashboard", layout="wide")


@st.cache_data
def load():
    df = pd.read_csv("superstore.csv", encoding="latin-1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")
    df["Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
    df["Year"] = df["Order Date"].dt.year
    return df


df = load()

# sidebar filters
st.sidebar.header("Filters")
years = st.sidebar.multiselect("Year", sorted(df["Year"].unique()), default=sorted(df["Year"].unique()))
regions = st.sidebar.multiselect("Region", sorted(df["Region"].unique()), default=sorted(df["Region"].unique()))
cats = st.sidebar.multiselect("Category", sorted(df["Category"].unique()), default=sorted(df["Category"].unique()))
d = df[df["Year"].isin(years) & df["Region"].isin(regions) & df["Category"].isin(cats)]

st.title("Superstore Sales Dashboard")
if d.empty:
    st.warning("No data for these filters.")
    st.stop()

# kpis
sales, profit = d["Sales"].sum(), d["Profit"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total sales", f"${sales:,.0f}")
c2.metric("Total profit", f"${profit:,.0f}")
c3.metric("Profit margin", f"{profit / sales:.1%}")
c4.metric("Orders", f"{d['Order ID'].nunique():,}")

# monthly trend
m = d.groupby("Month")[["Sales", "Profit"]].sum().reset_index()
st.plotly_chart(px.line(m, x="Month", y=["Sales", "Profit"], title="Monthly sales and profit"), use_container_width=True)

left, right = st.columns(2)

# which sub-categories make or lose money
sub = d.groupby("Sub-Category")[["Sales", "Profit"]].sum().sort_values("Profit").reset_index()
fig = px.bar(sub, x="Profit", y="Sub-Category", orientation="h", color="Profit",
             color_continuous_scale="RdYlGn", color_continuous_midpoint=0, title="Profit by sub-category")
left.plotly_chart(fig, use_container_width=True)

# discount vs profit margin
d = d.assign(Margin=d["Profit"] / d["Sales"])
disc = d.groupby("Discount").agg(Margin=("Margin", "mean"), Orders=("Order ID", "count")).reset_index()
fig = px.bar(disc, x="Discount", y="Margin", hover_data=["Orders"], title="Average profit margin by discount level")
fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
right.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)

reg = d.groupby(["Region", "Segment"])["Sales"].sum().reset_index()
left.plotly_chart(px.bar(reg, x="Region", y="Sales", color="Segment", title="Sales by region and customer segment"),
                  use_container_width=True)

st_df = d.groupby("State")["Profit"].sum().sort_values().head(10).reset_index()
right.plotly_chart(px.bar(st_df, x="Profit", y="State", orientation="h", title="10 states with lowest profit",
                          color_discrete_sequence=["indianred"]), use_container_width=True)

# top products table
st.subheader("Top 10 products by sales")
top = d.groupby("Product Name")[["Sales", "Profit", "Quantity"]].sum().sort_values("Sales", ascending=False).head(10)
st.dataframe(top.style.format({"Sales": "${:,.0f}", "Profit": "${:,.0f}"}), use_container_width=True)

st.download_button("Download filtered data (CSV)", d.to_csv(index=False), "superstore_filtered.csv")
