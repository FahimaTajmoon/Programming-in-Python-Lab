import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "..", "Dataset")
raw_path = os.path.join(DATA_DIR, "wfp_food_prices_bgd.csv")
if not os.path.exists(raw_path):
    raw_path = os.path.join(DATA_DIR, "raw", "wfp_food_prices_bgd.csv")

df = pd.read_csv(raw_path)
raw_df = df.copy()
clean_df = df.copy()
print("Original shape:", raw_df.shape)

print("\n===== Problem 1: Data Cleaning =====")

print("\n1. Missing values")
print(clean_df.isnull().sum())
print("Missing %:")
print((clean_df.isnull().mean() * 100).round(2))

print("\n2. Duplicate records")
print("Exact duplicates:", clean_df.duplicated().sum())
clean_df = clean_df.drop_duplicates()

print("\n3. Standardizing column names and values")
clean_df.columns = clean_df.columns.str.strip().str.lower().str.replace(" ", "_")
clean_df = clean_df.rename(columns={"admin1": "division", "admin2": "district"})
print(list(clean_df.columns))

for col in ["division", "district", "market", "category", "commodity", "unit", "pricetype"]:
    clean_df[col] = clean_df[col].str.strip()

market_fix = {
    "Amtoli": "Amtali",
    "Cox`s Bazar Sadar": "Cox's Bazar Sadar",
    "Kawran Bazar Dhaka": "Karwan Bazar (Dhaka)",
    "Mirpur 1 no.": "Mirpur 1 (Dhaka)",
    "Rangpur Municipality Market": "Rangpur Municipality",
    "Tangail sadar Market": "Tangail Sadar",
    "Teknaf Market": "Teknaf",
    "Ukhia Market": "Ukhia",
    "Sirajgonj Sadar": "Sirajganj Sadar",
}
print("Markets before fixing names:", clean_df["market"].nunique())
clean_df["market"] = clean_df["market"].replace(market_fix)
print("Markets after fixing names :", clean_df["market"].nunique())

print("\n4. Correcting data types")
clean_df["date"] = pd.to_datetime(clean_df["date"], errors="coerce")
clean_df["price"] = pd.to_numeric(clean_df["price"], errors="coerce")
print("Invalid dates or prices after conversion:", clean_df[["date", "price"]].isnull().sum().sum())
clean_df.info()

print("\n5. Invalid values and scope")
print("Prices <= 0:", (clean_df["price"] <= 0).sum())
outside = clean_df[(clean_df["latitude"] < 20) | (clean_df["latitude"] > 27) |
                   (clean_df["longitude"] < 88) | (clean_df["longitude"] > 93)]
print("Locations outside Bangladesh:", len(outside))

steps = [("Raw data", len(clean_df))]

clean_df = clean_df[clean_df["pricetype"] == "Retail"]
steps.append(("Retail prices only", len(clean_df)))

clean_df = clean_df[clean_df["date"].dt.year >= 2020]
steps.append(("2020 onwards", len(clean_df)))

print("Division-level aggregate rows:", clean_df["market"].str.contains("Division").sum())
clean_df = clean_df[~clean_df["market"].str.contains("Division")]
steps.append(("Drop division-level aggregates", len(clean_df)))

basket = {
    "Wheat flour": "Atta (wheat flour)",
    "Rice (coarse)": "Rice (coarse)",
    "Lentils (masur)": "Lentil (masur)",
    "Oil (palm)": "Palm oil",
    "Oil (soybean, fortified)": "Soybean oil",
    "Chili (green)": "Green chili",
    "Eggs (brown)": "Egg (brown)",
    "Sugar": "Sugar",
    "Garlic (imported, China)": "Garlic (imported)",
    "Meat (chicken, broiler)": "Chicken (broiler)",
    "Onions (imported, China)": "Onion (imported)",
    "Potatoes (Holland, white)": "Potato",
}
clean_df = clean_df[clean_df["commodity"].isin(basket)].copy()
clean_df["item"] = clean_df["commodity"].map(basket)
steps.append(("Keep 12 basket items", len(clean_df)))

print(clean_df.groupby(["item", "unit"]).size())
egg = clean_df["item"] == "Egg (brown)"
clean_df.loc[egg, "price"] = clean_df.loc[egg, "price"] * 12
clean_df.loc[egg, "unit"] = "dozen"
clean_df["unit"] = clean_df["unit"].replace({"KG": "kg", "L": "litre"})
print(clean_df["unit"].value_counts())

repeated = clean_df.duplicated(subset=["date", "market", "item"], keep=False)
print("Rows with more than one price for the same market, item and month:", repeated.sum())
print(clean_df[repeated].sort_values(["market", "item", "date"])[["date", "market", "item", "priceflag", "price"]].head(6))

clean_df = clean_df.groupby(["date", "market", "item"], as_index=False).agg(
    division=("division", "first"),
    district=("district", "first"),
    latitude=("latitude", "first"),
    longitude=("longitude", "first"),
    category=("category", "first"),
    unit=("unit", "first"),
    price=("price", "mean"),
)
steps.append(("One price per market, item and month", len(clean_df)))

print("\n===== Problem 2: Outlier Treatment =====")

chili_before = clean_df[clean_df["item"] == "Green chili"]["price"].copy()
Q1 = chili_before.quantile(0.25)
Q3 = chili_before.quantile(0.75)
IQR = Q3 - Q1
print("Green chili Q1:", round(Q1, 2), "Q3:", round(Q3, 2), "IQR:", round(IQR, 2))
print("1.5 x IQR bounds:", round(Q1 - 1.5 * IQR, 2), "to", round(Q3 + 1.5 * IQR, 2))
print("3 x IQR bounds  :", round(Q1 - 3 * IQR, 2), "to", round(Q3 + 3 * IQR, 2))

plt.figure(figsize=(7, 5))
plt.boxplot(chili_before)
plt.title("Green Chili Price - Before Treatment")
plt.ylabel("Price (BDT per kg)")
plt.show()

q1 = clean_df.groupby("item")["price"].transform(lambda s: s.quantile(0.25))
q3 = clean_df.groupby("item")["price"].transform(lambda s: s.quantile(0.75))
iqr = q3 - q1

out_15 = (clean_df["price"] < q1 - 1.5 * iqr) | (clean_df["price"] > q3 + 1.5 * iqr)
out_30 = (clean_df["price"] < q1 - 3 * iqr) | (clean_df["price"] > q3 + 3 * iqr)
print("Outliers with 1.5 x IQR:", out_15.sum())
print("Outliers with 3 x IQR  :", out_30.sum())
print(clean_df[out_30][["date", "market", "item", "price"]].sort_values("item"))

clean_df = clean_df[~out_30].copy()
steps.append(("Remove extreme outliers (3 x IQR)", len(clean_df)))

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].boxplot(chili_before)
ax[0].set_title("Green Chili - Before")
ax[0].set_ylabel("Price (BDT per kg)")
ax[1].boxplot(clean_df[clean_df["item"] == "Green chili"]["price"])
ax[1].set_title("Green Chili - After")
plt.tight_layout()
plt.show()

print("\nCleaning steps:")
print(pd.DataFrame(steps, columns=["Step", "Rows after"]).to_string(index=False))

clean_df["year"] = clean_df["date"].dt.year
clean_df["month_num"] = clean_df["date"].dt.month
clean_df = clean_df[["date", "year", "month_num", "division", "district", "market",
                     "latitude", "longitude", "category", "item", "unit", "price"]]
clean_df = clean_df.sort_values(["item", "market", "date"]).reset_index(drop=True)

print("\n===== Problem 3: Feature Preparation =====")

nominal_cols = ["division", "district", "market", "category", "item", "unit"]
ordinal_cols = []
print("Nominal attributes:", nominal_cols)
print("Ordinal attributes: none (no category has a natural order)")

features = clean_df.copy()
features["price_log"] = np.log1p(features["price"])
features["season"] = features["month_num"].map(
    {12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer",
     6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Autumn", 11: "Autumn"})
features["item_avg_price"] = features.groupby("item")["price"].transform("mean")
print(features[["date", "item", "price", "price_log", "season"]].head())

encoder = LabelEncoder()
features["item_encoded"] = encoder.fit_transform(features["item"])
print(features[["item", "item_encoded"]].drop_duplicates().sort_values("item_encoded"))

features = pd.get_dummies(features, columns=["division", "category", "unit", "season"], dtype=int)
print("Shape after one-hot encoding:", features.shape)

scale_cols = ["latitude", "longitude", "year", "month_num"]

minmax = MinMaxScaler()
print("Min-Max scaled:")
print(pd.DataFrame(minmax.fit_transform(features[scale_cols]), columns=scale_cols).describe().round(2))

standard = StandardScaler()
print("Standardized:")
print(pd.DataFrame(standard.fit_transform(features[scale_cols]), columns=scale_cols).describe().round(2))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(features["price"], bins=40, color="steelblue", edgecolor="black")
ax[0].set_title("Price - Original")
ax[0].set_xlabel("Price (BDT)")
ax[1].hist(features["price_log"], bins=40, color="seagreen", edgecolor="black")
ax[1].set_title("Price - Log Transformed")
ax[1].set_xlabel("log(1 + price)")
plt.tight_layout()
plt.show()

print("Skewness before:", round(features["price"].skew(), 3), "after:", round(features["price_log"].skew(), 3))

print("\n===== Problem 4: Complete Preprocessing =====")

X = features.drop(columns=["date", "district", "market", "item", "item_avg_price", "price", "price_log"])
y = features["price"]
print("Features:", X.shape, "Target:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
print("Train:", X_train.shape, "Test:", X_test.shape)

X_train = X_train.copy()
X_test = X_test.copy()
scaler = StandardScaler()
X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_test[scale_cols] = scaler.transform(X_test[scale_cols])
print("Train mean after scaling:", X_train[scale_cols].mean().round(2).to_dict())
print("Test mean after scaling :", X_test[scale_cols].mean().round(2).to_dict())

clean_out = clean_df.copy()
clean_out["date"] = clean_out["date"].dt.strftime("%Y-%m-%d")
clean_out.to_csv(os.path.join(DATA_DIR, "lab9_clean_prices.csv"), index=False)
X_train.assign(price=y_train).to_csv(os.path.join(DATA_DIR, "lab9_train.csv"), index=False)
X_test.assign(price=y_test).to_csv(os.path.join(DATA_DIR, "lab9_test.csv"), index=False)
print("Exported: lab9_clean_prices.csv, lab9_train.csv, lab9_test.csv")

processed_path = os.path.join(DATA_DIR, "bazaardor_clean_prices.csv")
if os.path.exists(processed_path):
    given = pd.read_csv(processed_path)
    print("Matches the given processed file (rows):", len(given) == len(clean_out))

print("\n===== Before vs After =====")
print("Rows     :", raw_df.shape[0], "->", clean_df.shape[0])
print("Columns  :", raw_df.shape[1], "->", clean_df.shape[1])
print("Markets  :", raw_df["market"].nunique(), "->", clean_df["market"].nunique())
print("Items    :", raw_df["commodity"].nunique(), "->", clean_df["item"].nunique())
print("Years    :", raw_df["date"].min()[:4], "-", raw_df["date"].max()[:4], "->",
      clean_df["year"].min(), "-", clean_df["year"].max())
print("Max price:", raw_df["price"].max(), "->", round(clean_df["price"].max(), 2))

print("\n===== Preprocessing Decision Log =====")
log = pd.DataFrame({
    "Issue": ["Missing values", "Duplicate records", "Inconsistent values", "Data types",
              "Invalid values", "Outliers", "Categorical encoding", "Feature scaling",
              "Feature transformation"],
    "Technique and Justification": [
        "None found, so no imputation needed",
        "No exact duplicates; same market-item-month rows averaged into one price",
        "Column names lower-case; 9 market names fixed; egg price per piece converted to per dozen",
        "date to datetime, price to numeric",
        "Wholesale rows, pre-2020 rows and division-level aggregates removed",
        "Per-item 3 x IQR; 1.5 x IQR would drop real seasonal spikes (e.g. green chili)",
        "One-hot for nominal columns; label encoding for item as a compact ID",
        "Min-Max and Standardization on latitude, longitude, year, month; fit on train only",
        "log1p(price) reduces skew; new features season and item average price",
    ],
})
print(log.to_string(index=False))