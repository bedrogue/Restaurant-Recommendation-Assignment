import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier

train_customers = pd.read_csv("train_customers.csv")
test_customers = pd.read_csv("test_customers.csv")
train_locations = pd.read_csv("train_locations.csv")
test_locations = pd.read_csv("test_locations.csv")
vendors = pd.read_csv("vendors.csv")
orders = pd.read_csv("orders.csv", low_memory=False)
sample = pd.read_csv("SampleSubmission.csv")

train_customers["gender"] = train_customers["gender"].map({"Male": 0, "Female": 1}).fillna(-1)
test_customers["gender"] = test_customers["gender"].map({"Male": 0, "Female": 1}).fillna(-1)

train_locations["location_type"] = train_locations["location_type"].map({"Home": 0, "Work": 1, "Other": 2}).fillna(-1)
test_locations["location_type"] = test_locations["location_type"].map({"Home": 0, "Work": 1, "Other": 2}).fillna(-1)

vendor_features = vendors[["id", "latitude", "longitude", "vendor_rating", "delivery_charge", "serving_distance"]].copy()
vendor_features.columns = ["vendor_id", "v_lat", "v_lon", "vendor_rating", "delivery_charge", "serving_distance"]

order_features = orders.groupby(["customer_id", "vendor_id"]).agg({
    "grand_total": "mean",
    "item_count": "mean",
    "deliverydistance": "mean"
}).reset_index()
order_features.columns = ["customer_id", "vendor_id", "avg_spend", "avg_items", "avg_delivery_dist"]

positive = orders[["customer_id", "vendor_id", "LOCATION_NUMBER"]].drop_duplicates()
positive.columns = ["customer_id", "vendor_id", "location_number"]
positive["target"] = 1

all_vendors = orders["vendor_id"].unique()
negatives = []
np.random.seed(42)

for (cust, loc), grp in positive.groupby(["customer_id", "location_number"]):
    used = set(grp["vendor_id"])
    not_used = [v for v in all_vendors if v not in used]
    sample_size = min(len(used), len(not_used))
    sampled = np.random.choice(not_used, sample_size, replace=False)
    for v in sampled:
        negatives.append([cust, v, loc, 0])

negative = pd.DataFrame(negatives, columns=["customer_id", "vendor_id", "location_number", "target"])
train_data = pd.concat([positive, negative], ignore_index=True)

train_data = train_data.merge(train_customers[["customer_id", "gender", "verified"]], on="customer_id", how="left")
train_data = train_data.merge(train_locations[["customer_id", "location_number", "location_type", "latitude", "longitude"]], on=["customer_id", "location_number"], how="left")
train_data = train_data.merge(vendor_features, on="vendor_id", how="left")
train_data = train_data.merge(order_features, on=["customer_id", "vendor_id"], how="left")

train_data["distance_to_vendor"] = np.sqrt((train_data["latitude"] - train_data["v_lat"])**2 + (train_data["longitude"] - train_data["v_lon"])**2)

features = [
    "gender", "verified", "location_type", "latitude", "longitude",
    "v_lat", "v_lon", "vendor_rating", "delivery_charge", "serving_distance",
    "avg_spend", "avg_items", "avg_delivery_dist", "distance_to_vendor"
]

X_train = train_data[features].fillna(-1)
y_train = train_data["target"]

model = LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

sample[["customer_id", "location_number", "vendor_id"]] = sample["CID X LOC_NUM X VENDOR"].str.split(" X ", expand=True)
sample["location_number"] = sample["location_number"].astype(int)
sample["vendor_id"] = sample["vendor_id"].astype(int)

test_data = sample[["CID X LOC_NUM X VENDOR", "customer_id", "location_number", "vendor_id"]].copy()
test_data = test_data.merge(test_customers[["customer_id", "gender", "verified"]], on="customer_id", how="left")
test_data = test_data.merge(test_locations[["customer_id", "location_number", "location_type", "latitude", "longitude"]], on=["customer_id", "location_number"], how="left")
test_data = test_data.merge(vendor_features, on="vendor_id", how="left")
test_data = test_data.merge(order_features, on=["customer_id", "vendor_id"], how="left")

test_data["distance_to_vendor"] = np.sqrt((test_data["latitude"] - test_data["v_lat"])**2 + (test_data["longitude"] - test_data["v_lon"])**2)

test_data["score"] = model.predict_proba(test_data[features].fillna(-1))[:, 1]
test_data["rank"] = test_data.groupby(["customer_id", "location_number"])["score"].rank(ascending=False, method="first")
test_data["target"] = (test_data["rank"] == 1).astype(int)

submission = test_data[["CID X LOC_NUM X VENDOR", "target"]]
submission.to_csv("submission.csv", index=False)

print("submission.csv created successfully")
