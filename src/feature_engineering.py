
import pandas as pd
import os

# ==========================================
# 1. LOAD DATASETS
# ==========================================

transactions = pd.read_csv("data/raw/transactions.csv")
nodes = pd.read_csv("data/raw/nodes.csv")

required_columns = ["sourceNodeId", "targetNodeId", "value"]

if not all(col in transactions.columns for col in required_columns):
    raise ValueError("Transaction dataset is missing required columns.")

transactions["value"] = pd.to_numeric(
    transactions["value"], errors="coerce"
).fillna(0)

# ==========================================
# 2. BASIC TRANSACTION FEATURES
# ==========================================

outgoing = transactions.groupby("sourceNodeId")
incoming = transactions.groupby("targetNodeId")

outgoing_count = outgoing.size()
incoming_count = incoming.size()

total_sent = outgoing["value"].sum()
total_received = incoming["value"].sum()

unique_receivers = outgoing["targetNodeId"].nunique()
unique_senders = incoming["sourceNodeId"].nunique()

avg_outgoing_amount = outgoing["value"].mean()
avg_incoming_amount = incoming["value"].mean()

max_outgoing_amount = outgoing["value"].max()
max_incoming_amount = incoming["value"].max()

# ==========================================
# 3. COMBINE FEATURES
# ==========================================

features = pd.DataFrame(index=pd.Index(
    set(transactions["sourceNodeId"]) |
    set(transactions["targetNodeId"]),
    name="nodeid"
))

features["outgoing_count"] = outgoing_count
features["incoming_count"] = incoming_count
features["total_sent"] = total_sent
features["total_received"] = total_received
features["unique_receivers"] = unique_receivers
features["unique_senders"] = unique_senders
features["avg_outgoing_amount"] = avg_outgoing_amount
features["avg_incoming_amount"] = avg_incoming_amount
features["max_outgoing_amount"] = max_outgoing_amount
features["max_incoming_amount"] = max_incoming_amount

features = features.fillna(0)

# ==========================================
# 4. ADD BEHAVIOURAL FEATURES
# ==========================================

features["total_transaction_count"] = (
    features["outgoing_count"] + features["incoming_count"]
)

features["total_transaction_value"] = (
    features["total_sent"] + features["total_received"]
)

features["net_flow"] = (
    features["total_received"] - features["total_sent"]
)

features["pass_through_ratio"] = (
    features["total_sent"] /
    features["total_received"].replace(0, 1)
)

features["incoming_outgoing_count_ratio"] = (
    features["incoming_count"] /
    features["outgoing_count"].replace(0, 1)
)

# ==========================================
# 5. MERGE WITH NODE LABELS
# ==========================================

dataset = nodes.merge(
    features,
    left_on="nodeid",
    right_index=True,
    how="left"
)

feature_columns = [
    "outgoing_count",
    "incoming_count",
    "total_sent",
    "total_received",
    "unique_receivers",
    "unique_senders",
    "avg_outgoing_amount",
    "avg_incoming_amount",
    "max_outgoing_amount",
    "max_incoming_amount",
    "total_transaction_count",
    "total_transaction_value",
    "net_flow",
    "pass_through_ratio",
    "incoming_outgoing_count_ratio"
]

dataset[feature_columns] = dataset[feature_columns].fillna(0)

# ==========================================
# 6. DISPLAY AND SAVE
# ==========================================

print("\nENGINEERED FEATURES:")
print(dataset[feature_columns].head())

print("\nTOTAL FEATURES:", len(feature_columns))
print("\nDATASET SHAPE:", dataset.shape)

print("\nFRAUD LABEL DISTRIBUTION:")
print(dataset["isFraud"].value_counts())

os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/account_features.csv"
dataset.to_csv(output_path, index=False)

print("\nFEATURE ENGINEERING COMPLETED!")
print("Saved to:", output_path)
