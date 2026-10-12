import pandas as pd

# Load the processed dataset
dataset = pd.read_csv("data/processed/account_features.csv")

# Display the dataset size
print("DATASET SHAPE:")
print(dataset.shape)

# Display fraud label counts
print("\nFRAUD LABEL COUNTS:")
print(dataset["isFraud"].value_counts())

# Display fraud label proportions
print("\nFRAUD LABEL PROPORTIONS:")
print(dataset["isFraud"].value_counts(normalize=True))

# Select transaction behaviour features
feature_columns = [
    "outgoing_count",
    "total_sent",
    "unique_receivers",
    "incoming_count",
    "total_received",
    "unique_senders"
]

# Compare feature averages for each fraud label
print("\nAVERAGE FEATURES BY FRAUD LABEL:")
print(dataset.groupby("isFraud")[feature_columns].mean().T)

# Compare feature medians for each fraud label
print("\nMEDIAN FEATURES BY FRAUD LABEL:")
print(dataset.groupby("isFraud")[feature_columns].median().T)

# Check how many accounts belong to each label
print("\nACCOUNT COUNTS BY LABEL:")
print(dataset["isFraud"].value_counts().sort_index())

# Check the percentage of each label
print("\nLABEL PERCENTAGES:")
print(
    (dataset["isFraud"].value_counts(normalize=True)
     .sort_index() * 100).round(2)
)

# Check missing values in the processed dataset
print("\nMISSING VALUES:")
print(dataset.isnull().sum())

# Check whether the account IDs are unique
print("\nDUPLICATE ACCOUNT IDs:")
print(dataset["nodeid"].duplicated().sum())

# Check whether any engineered feature has negative values
feature_columns = [
    "outgoing_count",
    "total_sent",
    "unique_receivers",
    "incoming_count",
    "total_received",
    "unique_senders"
]

print("\nNEGATIVE FEATURE VALUES:")
print((dataset[feature_columns] < 0).sum())