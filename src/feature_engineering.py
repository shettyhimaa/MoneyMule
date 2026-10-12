import pandas as pd

# Load the transaction dataset
transactions = pd.read_csv("data/raw/transactions.csv")

# Calculate outgoing transaction count for each node
outgoing_count = transactions.groupby("sourceNodeId").size()

print("OUTGOING TRANSACTION COUNT")
print(outgoing_count.head())

# Calculate total amount sent by each node
total_sent = transactions.groupby("sourceNodeId")["value"].sum()

print("\nTOTAL AMOUNT SENT")
print(total_sent.head())

# Calculate number of unique receivers for each node
unique_receivers = transactions.groupby("sourceNodeId")["targetNodeId"].nunique()

print("\nUNIQUE RECEIVERS")
print(unique_receivers.head())

# Calculate incoming transaction count for each node
incoming_count = transactions.groupby("targetNodeId").size()

print("\nINCOMING TRANSACTION COUNT")
print(incoming_count.head())

# Calculate total amount received by each node
total_received = transactions.groupby("targetNodeId")["value"].sum()

print("\nTOTAL AMOUNT RECEIVED")
print(total_received.head())

# Calculate number of unique senders for each node
unique_senders = transactions.groupby("targetNodeId")["sourceNodeId"].nunique()

print("\nUNIQUE SENDERS")
print(unique_senders.head())
# Combine all features into one DataFrame
features = pd.DataFrame({
    "outgoing_count": outgoing_count,
    "total_sent": total_sent,
    "unique_receivers": unique_receivers,
    "incoming_count": incoming_count,
    "total_received": total_received,
    "unique_senders": unique_senders
})

# Fill missing feature values with zero
features = features.fillna(0)

# Give the index a meaningful name
features.index.name = "nodeid"

# Display the combined features
print("\nCOMBINED FEATURE TABLE:")
print(features.head())

# Display the shape of the feature table
print("\nFEATURE TABLE SHAPE:")
print(features.shape)
# Load the node dataset
nodes = pd.read_csv("data/raw/nodes.csv")

print("\nNODE DATASET SHAPE:")
print(nodes.shape)

print("\nFRAUD LABEL DISTRIBUTION:")
print(nodes["isFraud"].value_counts())

print("\nFRAUD LABEL PROPORTIONS:")
print(nodes["isFraud"].value_counts(normalize=True))

# Merge node information with engineered transaction features
dataset = nodes.merge(
    features,
    left_on="nodeid",
    right_index=True,
    how="left"
)

# Fill missing transaction features with zero
feature_columns = [
    "outgoing_count",
    "total_sent",
    "unique_receivers",
    "incoming_count",
    "total_received",
    "unique_senders"
]

dataset[feature_columns] = dataset[feature_columns].fillna(0)

# Display the merged dataset
print("\nMERGED DATASET:")
print(dataset.head())

print("\nMERGED DATASET SHAPE:")
print(dataset.shape)

# Check whether any transaction features are missing
print("\nMISSING FEATURE VALUES:")
print(dataset[feature_columns].isnull().sum())

# Count nodes with no recorded transactions
no_transactions = (
    (dataset["outgoing_count"] == 0) &
    (dataset["incoming_count"] == 0)
).sum()

print("\nNODES WITH NO RECORDED TRANSACTIONS:")
print(no_transactions)

# Save the engineered dataset
output_path = "data/processed/account_features.csv"

dataset.to_csv(output_path, index=False)

print("\nPROCESSED DATASET SAVED!")
print("File:", output_path)
print("Final dataset shape:", dataset.shape)