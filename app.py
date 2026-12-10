
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="E-Commerce Customer Analytics",
    page_icon="🛍️",
    layout="wide"
)

sns.set_style("darkgrid")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("ecommerce_customers.csv")

df = load_data()

# Dashboard title
st.title("🛍️ E-Commerce Customer Analytics")
st.write(
    "Explore customer behavior, shopping patterns "
    "and yearly spending."
)

# Sidebar filters
st.sidebar.header("Customer Filters")

min_membership = float(df["Length of Membership"].min())
max_membership = float(df["Length of Membership"].max())

membership_range = st.sidebar.slider(
    "Membership Length",
    min_value=min_membership,
    max_value=max_membership,
    value=(min_membership, max_membership)
)

min_spending = float(df["Yearly Amount Spent"].min())
max_spending = float(df["Yearly Amount Spent"].max())

spending_range = st.sidebar.slider(
    "Yearly Spending",
    min_value=min_spending,
    max_value=max_spending,
    value=(min_spending, max_spending)
)

# Filter dataset
filtered_df = df[
    (df["Length of Membership"].between(*membership_range)) &
    (df["Yearly Amount Spent"].between(*spending_range))
].copy()

# Dashboard metrics
st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", len(filtered_df))

col2.metric(
    "Average Spending",
    f"${filtered_df['Yearly Amount Spent'].mean():,.2f}"
    if not filtered_df.empty else "N/A"
)

col3.metric(
    "Avg Membership",
    f"{filtered_df['Length of Membership'].mean():.2f}"
    if not filtered_df.empty else "N/A"
)

col4.metric(
    "Highest Spending",
    f"${filtered_df['Yearly Amount Spent'].max():,.2f}"
    if not filtered_df.empty else "N/A"
)

st.divider()

if filtered_df.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

# Graph 1: Spending distribution
st.subheader("1. Yearly Spending Distribution")

fig, ax = plt.subplots(figsize=(10, 4))
sns.histplot(
    filtered_df["Yearly Amount Spent"],
    kde=True,
    ax=ax
)
ax.set_title("Distribution of Yearly Customer Spending")
ax.set_xlabel("Yearly Amount Spent")
ax.set_ylabel("Number of Customers")
st.pyplot(fig)
plt.close(fig)

# Graph 2: App usage vs spending
st.subheader("2. App Usage vs Yearly Spending")

fig, ax = plt.subplots(figsize=(10, 4))
sns.scatterplot(
    data=filtered_df,
    x="Time on App",
    y="Yearly Amount Spent",
    ax=ax
)
ax.set_title("Time on App vs Yearly Spending")
ax.set_xlabel("Time on App")
ax.set_ylabel("Yearly Amount Spent")
st.pyplot(fig)
plt.close(fig)

# Graph 3: Website usage vs spending
st.subheader("3. Website Usage vs Yearly Spending")

fig, ax = plt.subplots(figsize=(10, 4))
sns.scatterplot(
    data=filtered_df,
    x="Time on Website",
    y="Yearly Amount Spent",
    ax=ax
)
ax.set_title("Time on Website vs Yearly Spending")
ax.set_xlabel("Time on Website")
ax.set_ylabel("Yearly Amount Spent")
st.pyplot(fig)
plt.close(fig)

# Graph 4: Membership vs spending
st.subheader("4. Membership Length vs Spending")

fig, ax = plt.subplots(figsize=(10, 4))
sns.scatterplot(
    data=filtered_df,
    x="Length of Membership",
    y="Yearly Amount Spent",
    ax=ax
)
ax.set_title("Membership Length vs Yearly Spending")
ax.set_xlabel("Length of Membership")
ax.set_ylabel("Yearly Amount Spent")
st.pyplot(fig)
plt.close(fig)

# Graph 5: App vs Website comparison
st.subheader("5. App and Website Correlation Comparison")

app_corr = filtered_df["Time on App"].corr(
    filtered_df["Yearly Amount Spent"]
)

website_corr = filtered_df["Time on Website"].corr(
    filtered_df["Yearly Amount Spent"]
)

comparison = pd.DataFrame({
    "Platform": ["App", "Website"],
    "Correlation": [app_corr, website_corr]
})

fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(
    data=comparison,
    x="Platform",
    y="Correlation",
    ax=ax
)
ax.set_title("Platform Usage vs Yearly Spending")
ax.set_xlabel("Platform")
ax.set_ylabel("Correlation with Spending")
st.pyplot(fig)
plt.close(fig)

# Graph 6: Correlation heatmap
st.subheader("6. Customer Data Correlation Heatmap")

numeric_df = filtered_df.select_dtypes(
    include=np.number
)

fig, ax = plt.subplots(figsize=(11, 6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax
)
ax.set_title("Correlation Between Customer Variables")
st.pyplot(fig)
plt.close(fig)

# Main findings
st.divider()
st.subheader("Key Findings")

st.write(
    f"- Average yearly customer spending is "
    f"${filtered_df['Yearly Amount Spent'].mean():,.2f}."
)

st.write(
    f"- Average membership length is "
    f"{filtered_df['Length of Membership'].mean():.2f}."
)

if app_corr > website_corr:
    st.write("- App usage has a stronger positive correlation with spending.")
elif website_corr > app_corr:
    st.write("- Website usage has a stronger positive correlation with spending.")
else:
    st.write("- App and website usage have equal correlations with spending.")

membership_corr = filtered_df[
    "Length of Membership"
].corr(filtered_df["Yearly Amount Spent"])

st.write(
    f"- Membership length correlation with spending: "
    f"{membership_corr:.2f}."
)

# Raw data
st.divider()

if st.checkbox("Show Raw Customer Data"):
    st.dataframe(filtered_df, use_container_width=True)

st.caption("E-Commerce Customer Behavior and Purchase Analysis")
