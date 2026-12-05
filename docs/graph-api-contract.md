# MoneyMule Graph API Contract

## Endpoints

### `GET /graph/summary`
Returns global NetworkX topology statistics (`reports/graph_analysis_summary.json`, excluding ground-truth label diagnostics) and top flagged accounts (`suspicious_pattern_count > 0`).

### `GET /accounts/{account_id}/network?limit=50`
Builds a 1-hop directed `MultiDiGraph` around `account_id` and formats it via `backend.graph.visualization.to_sankey_data`:
- `account_id`: `string`
- `node_count`: `integer`
- `edge_count`: `integer`
- `sankey`: `{ nodes: [{ id, name, index }], node_labels: string[], links: [{ source, target, source_id, target_id, value, transaction_count, transaction_ids }] }`
- `transactions`: sampled `TransactionRecord[]` involving `account_id`
