import pandas as pd

# Load the transaction dataset
transactions = pd.read_csv("data/raw/transactions.csv")

# Display the first five rows
print("FIRST FIVE TRANSACTIONS:")
print(transactions.head())

# Display the number of rows and columns
print("\nDATASET SHAPE:")
print(transactions.shape)

# Display the column names
print("\nCOLUMN NAMES:")
print(transactions.columns.tolist())

# Display information about the columns
print("\nDATASET INFORMATION:")
transactions.info()

# Display basic statistical information
print("\nBASIC STATISTICS:")
print(transactions.describe())

# Count transactions for each time step
print("\nTRANSACTIONS PER TIME STEP:")
print(transactions["time"].value_counts().sort_index())

# Check for duplicate transaction rows
print("\nDUPLICATE TRANSACTIONS:")
print(transactions.duplicated().sum())

# Check for missing values
print("\nMISSING VALUES:")
print(transactions.isnull().sum())

# Check for zero or negative transaction values
print("\nNON-POSITIVE TRANSACTION VALUES:")
print((transactions["value"] <= 0).sum())

# Check the number of unique source nodes
print("\nUNIQUE SOURCE NODES:")
print(transactions["sourceNodeId"].nunique())

# Check the number of unique target nodes
print("\nUNIQUE TARGET NODES:")
print(transactions["targetNodeId"].nunique())

# Display the minimum and maximum transaction values
print("\nTRANSACTION VALUE RANGE:")
print("Minimum:", transactions["value"].min())
print("Maximum:", transactions["value"].max())

# Display the unique time steps
print("\nUNIQUE TIME STEPS:")
time_steps = sorted(transactions["time"].unique())

print("Number of unique time steps:", len(time_steps))
print("First 10 time steps:", time_steps[:10])
print("Last 10 time steps:", time_steps[-10:])