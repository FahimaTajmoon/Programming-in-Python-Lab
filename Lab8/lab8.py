import os
import pandas as pd
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
path1 = os.path.join(BASE, "..", "Dataset", "wfp_food_prices_bgd.csv")
path2 = os.path.join(BASE, "..", "Dataset", "raw", "wfp_food_prices_bgd.csv")
DATA_PATH = path1 if os.path.exists(path1) else path2
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

print(df.head())
df.info()
print("Numerical attributes  : price, usdprice, latitude, longitude")
print("Categorical attributes: commodity, admin1, category, unit, pricetype")

retail_kg = df[(df["pricetype"] == "Retail") & (df["unit"] == "KG")]

items = ["Rice (coarse)", "Wheat flour", "Lentils (masur)"]
monthly = retail_kg[retail_kg["commodity"].isin(items)].groupby(["date", "commodity"])["price"].mean().unstack()

plt.figure(figsize=(11, 5))
for item in items:
    plt.plot(monthly.index, monthly[item], marker=".", label=item)
plt.title("Monthly Average Retail Price of Staple Items")
plt.xlabel("Month")
plt.ylabel("Average price (BDT per kg)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(9, 5))
plt.scatter(df["price"], df["usdprice"], alpha=0.4, s=10)
plt.title("Price in BDT vs Price in USD")
plt.xlabel("Price (BDT)")
plt.ylabel("Price (USD)")
plt.grid(alpha=0.3)
plt.show()

print("Correlation:", round(df["price"].corr(df["usdprice"]), 3))

top_items = df["commodity"].value_counts().head(10)

plt.figure(figsize=(11, 5))
plt.bar(top_items.index, top_items.values, color="steelblue")
plt.title("Top 10 Commodities by Number of Records")
plt.xlabel("Commodity")
plt.ylabel("Number of records")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

lentil = retail_kg[retail_kg["commodity"] == "Lentils (masur)"]["price"]

plt.figure(figsize=(9, 5))
plt.hist(lentil, bins=30, color="darkorange", edgecolor="black")
plt.title("Distribution of Lentils (masur) Retail Price")
plt.xlabel("Price (BDT per kg)")
plt.ylabel("Frequency")
plt.show()

print(lentil.describe().round(2))

cat_counts = df["category"].value_counts()

plt.figure(figsize=(8, 8))
plt.pie(cat_counts.values, labels=cat_counts.index, autopct="%1.1f%%", startangle=90)
plt.title("Share of Records by Food Category")
plt.show()

rice_price = retail_kg[retail_kg["commodity"] == "Rice (coarse)"]["price"]
div_counts = df["admin1"].value_counts()

fig, ax = plt.subplots(1, 2, figsize=(13, 5))

ax[0].hist(rice_price, bins=25, color="seagreen", edgecolor="black")
ax[0].set_title("Distribution of Rice (coarse) Retail Price")
ax[0].set_xlabel("Price (BDT per kg)")
ax[0].set_ylabel("Frequency")

ax[1].bar(div_counts.index, div_counts.values, color="slateblue")
ax[1].set_title("Number of Records per Division")
ax[1].set_xlabel("Division")
ax[1].set_ylabel("Number of records")
ax[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()

type_counts = df["pricetype"].value_counts()
palm = df[(df["commodity"] == "Oil (palm)") & (df["unit"] == "L")]["price"]

fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))

ax[0].bar(type_counts.index, type_counts.values, color=["#4c72b0", "#dd8452"])
ax[0].set_title("Records by Price Type")
ax[0].set_xlabel("Price type")
ax[0].set_ylabel("Number of records")

ax[1].hist(palm, bins=25, color="goldenrod", edgecolor="black")
ax[1].set_title("Distribution of Palm Oil Price")
ax[1].set_xlabel("Price (BDT per litre)")
ax[1].set_ylabel("Frequency")

ax[2].pie(cat_counts.values, labels=cat_counts.index, autopct="%1.1f%%", startangle=90)
ax[2].set_title("Share of Records by Food Category")

plt.tight_layout()
plt.show()