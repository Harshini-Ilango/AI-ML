import pandas as pd
import matplotlib.pyplot as plt

sales = pd.read_csv("Sales.csv")

print(sales.head())

print("\nMissing Values")
print(sales.isnull().sum())

sales["Quantity"] = sales["Quantity"].fillna(0)

sales["Price"] = sales["Price"].fillna(sales["Price"].mean())

print("\nMissing Values After Cleaning")

print(sales.isnull().sum())

# Create Revenue Column
sales["Revenue"] = sales["Quantity"] * sales["Price"]

print("\nDataset with Revenue")
print(sales.head())

# Revenue by Category
category_revenue = sales.groupby("Category")["Revenue"].sum()

print("\nRevenue by Category")
print(category_revenue)

# Top 10 Customers
top_customers = sales.sort_values(by="Revenue", ascending=False).head(10)

print("\nTop 10 Customers")
print(top_customers)

# Convert Date column to Date format
sales["Date"] = pd.to_datetime(sales["Date"])

# Extract Month Name
sales["Month"] = sales["Date"].dt.strftime("%B")

print("\nMonth Column Added")
print(sales[["Date", "Month"]].head())

monthly_sales = sales.groupby("Month")["Revenue"].sum()

print("\nMonthly Sales")
print(monthly_sales)

# Revenue by Category Plot

category_revenue.plot(kind="bar")

plt.title("Revenue by Product Category")
plt.xlabel("Category")
plt.ylabel("Revenue")

plt.tight_layout()

plt.savefig("Plots/category_revenue.png")

plt.show()

# Monthly Sales Plot

monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Revenue")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("Plots/monthly_sales.png")

plt.show()

#output
sales.to_csv("output/cleaned_sales.csv", index=False)

summary = sales.describe()

summary.to_csv("output/summary_statistics.csv")

top_customers.to_csv("output/top10_customers.csv", index=False)
