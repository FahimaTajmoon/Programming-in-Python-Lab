import os
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

rice_prices = pd.Series([52, 55, 50, 58], index=["Dhaka", "Khulna", "Sylhet", "Rangpur"])
print(rice_prices)

sample = pd.DataFrame({
    "commodity": ["Rice (coarse)", "Lentils (masur)", "Sugar"],
    "unit": ["KG", "KG", "KG"],
    "price": [55.0, 110.0, 120.0],
})
print(sample)

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "..", "Dataset", "wfp_food_prices_bgd.csv"), parse_dates=["date"])

print("\n===== Problem 1 =====")

print(df.head(10))

rows, cols = df.shape
print("Rows:", rows, "Columns:", cols)

print(list(df.columns))

print(df.dtypes)
df.info()

print(df.describe().round(2))

numerical_cols = ["latitude", "longitude", "price", "usdprice"]
categorical_cols = ["admin1", "admin2", "market", "category", "commodity", "unit", "priceflag", "pricetype", "currency"]
print("Numerical  :", numerical_cols)
print("Categorical:", categorical_cols)
print(df[categorical_cols].nunique())

print("\n===== Problem 2 =====")

print(df["commodity"].head())
print(df["price"].head())

print(df[["market", "commodity", "price"]].head())

print(df.loc[0:4, ["date", "admin1", "commodity", "unit", "price"]])

print(df.iloc[100:105, 0:8])

expensive = df[df["price"] > 500]
print("Records with price > 500:", len(expensive))
print(expensive[["date", "market", "commodity", "unit", "pricetype", "price"]].head())

rice = df[(df["commodity"] == "Rice (coarse)") & (df["pricetype"] == "Retail")]
print("Retail rice records:", len(rice))
print(rice[["date", "market", "unit", "price"]].head())

rice_dhaka = df[
    (df["commodity"] == "Rice (coarse)") &
    (df["admin1"] == "Dhaka") &
    (df["price"] > 60)
]
print("Matching records:", len(rice_dhaka))
print(rice_dhaka[["date", "admin2", "market", "price"]].head())

print("\n===== Problem 3 =====")

print(df.sort_values(by="price")[["date", "market", "commodity", "unit", "price"]].head())

print(df.sort_values(by="price", ascending=False)[["date", "market", "commodity", "unit", "price"]].head())

print(df.nlargest(10, "price")[["date", "admin1", "market", "commodity", "unit", "pricetype", "price"]])

print("Mean price  :", round(df["price"].mean(), 2))
print("Median price:", round(df["price"].median(), 2))
print("Rice mean   :", round(rice["price"].mean(), 2))
print("Rice median :", round(rice["price"].median(), 2))

print("Max price:", df["price"].max())
print("Min price:", df["price"].min())

print(df["commodity"].value_counts().head(15))

retail_kg = df[(df["pricetype"] == "Retail") & (df["unit"] == "KG")]