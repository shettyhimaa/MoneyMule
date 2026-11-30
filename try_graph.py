
import pandas as pd
from backend.graph.graph_builder import build_transaction_graph

transactions = pd.DataFrame([
    {
        "transaction_id": "T1",
        "sender_id": "A101",
        "receiver_id": "A205",
        "amount": 20000,
        "timestamp": "2026-10-12T10:00:00Z",
    },
    {
        "transaction_id": "T2",
        "sender_id": "A205",
        "receiver_id": "A309",
        "amount": 18000,
        "timestamp": "2026-10-12T10:03:00Z",
    },
])

graph = build_transaction_graph(transactions)

print("Accounts:", list(graph.nodes))
print("Transfers:", graph.number_of_edges())

for sender, receiver, data in graph.edges(data=True):
    print(sender, "->", receiver, "| Amount:", data["amount"])

