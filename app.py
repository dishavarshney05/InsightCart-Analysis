import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.title("Insight Cart Analytics")

df = pd.read_csv("blinkit_data.csv")

st.write("Dataset Preview")
st.write(df.head())
st.write(df.head(10))
st.write(df.head(20))
st.write(df.tail(10))
df.shape
st.write(("Size Of Data:",df.shape))
df.columns
df.dtypes
st.write((df['Item Fat Content'].unique()))
df['Item Fat Content']=df['Item Fat Content'].replace({'LF':'Low Fat','low fat':'Low Fat','reg':'Regular'})
st.write((df['Item Fat Content'].unique()))
#Total Sales
total_sales= df['Sales'].sum()
#Average Sales
avg_sales = df['Sales'].mean()
#No. of Items Sold
no_of_items_sold=df['Sales'].count()
#Average Rating
avg_ratings=df['Rating'].mean()
#Display
st.write(f"Total Sales: ${total_sales:,.1f}")
st.write(f"Average Sales: ${avg_sales:,.1f}")
st.write(f"No. of Items Sold: {no_of_items_sold:,.1f}")
st.write(f"Average Rating: {avg_ratings:,.1f}")
sales_by_fat = df.groupby('Item Fat Content')['Sales'].sum()

fig, ax = plt.subplots()
ax.pie(sales_by_fat, labels=sales_by_fat.index, autopct='%.1f%%', startangle=90)
ax.set_title('Sales by Fat Content')
ax.axis('equal')

st.pyplot(fig)
st.subheader("Total Sales by Item Type")

sales_by_type = df.groupby('Item Type')['Sales'].sum().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10,6))
bars = ax.bar(sales_by_type.index, sales_by_type.values)

ax.set_xticklabels(sales_by_type.index, rotation=90)
ax.set_xlabel("Item Type")
ax.set_ylabel("Total Sales")
ax.set_title("Total Sales by Item Type")

for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
            f'{bar.get_height():,.0f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()

st.pyplot(fig)
st.subheader("Outlet Tier by Item Fat Content")

grouped = df.groupby(['Outlet Location Type', 'Item Fat Content'])['Sales'].sum().unstack()
grouped = grouped[['Regular', 'Low Fat']]

fig, ax = plt.subplots(figsize=(8,5))

grouped.plot(kind='bar', ax=ax)

ax.set_xlabel("Outlet Location Tier")
ax.set_ylabel("Total Sales")
ax.set_title("Outlet Tier by Item Fat Content")
ax.legend(title="Item Fat Content")

plt.tight_layout()

st.pyplot(fig)
st.subheader("Outlet Establishment Year vs Sales")

sales_by_year = df.groupby('Outlet Establishment Year')['Sales'].sum().sort_index()

fig, ax = plt.subplots(figsize=(9,5))

ax.plot(sales_by_year.index, sales_by_year.values, marker='o', linestyle='-')

ax.set_xlabel("Outlet Establishment Year")
ax.set_ylabel("Total Sales")
ax.set_title("Outlet Establishment")

for x, y in zip(sales_by_year.index, sales_by_year.values):
    ax.text(x, y, f'{y:,.0f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()

st.pyplot(fig)
st.subheader("Sales by Outlet Size")

sales_by_size = df.groupby('Outlet Size')['Sales'].sum()

fig, ax = plt.subplots(figsize=(4,4))

ax.pie(sales_by_size, labels=sales_by_size.index, autopct='%1.1f%%', startangle=90)

ax.set_title("Outlet Size")

plt.tight_layout()

st.pyplot(fig)
st.subheader("Total Sales by Outlet Location Type")

sales_by_location = df.groupby('Outlet Location Type')['Sales'].sum().reset_index()
sales_by_location = sales_by_location.sort_values('Sales', ascending=False)

fig, ax = plt.subplots(figsize=(8,5))

sns.barplot(x='Sales', y='Outlet Location Type', data=sales_by_location, ax=ax)

ax.set_title("Total Sales by Outlet Location Type")
ax.set_xlabel("Total Sales")
ax.set_ylabel("Outlet Location Type")

plt.tight_layout()

st.pyplot(fig)
df_ml = df.copy()

df_ml = df_ml.drop(['Item Identifier', 'Outlet Identifier'], axis=1)

df_ml = pd.get_dummies(df_ml, drop_first=True)
from sklearn.model_selection import train_test_split

# Features and target
X = df_ml.drop('Sales', axis=1)
y = df_ml['Sales']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

st.subheader("Train Test Split")

st.write("Training data shape:", X_train.shape)
st.write("Testing data shape:", X_test.shape)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Train model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("R2 Score", f"{r2:.3f}")
col2.metric("RMSE", f"{rmse:.2f}")
st.subheader("Top 10 Important Features")

importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)[:10]

fig, ax = plt.subplots(figsize=(8,5))

importance.plot(kind='barh', ax=ax)

ax.set_title("Top 10 Important Features")
ax.set_xlabel("Importance Score")

plt.tight_layout()

st.pyplot(fig)