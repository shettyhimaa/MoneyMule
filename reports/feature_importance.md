# MoneyMule: Feature Importance Report

Feature importances across trained tree-based models (sorted by `XGBoost`).

| Rank | Feature | XGBoost | Random Forest | Decision Tree |
|---:|---|---:|---:|---:|
| 1 | `total_transaction_count` | 0.1418 | 0.0747 | 0.0863 |
| 2 | `transaction_amount_range` | 0.1054 | 0.1816 | 0.4830 |
| 3 | `connected_accounts` | 0.0596 | 0.0246 | 0.0065 |
| 4 | `unique_receivers` | 0.0495 | 0.0130 | 0.0177 |
| 5 | `out_degree` | 0.0490 | 0.0134 | 0.0000 |
| 6 | `incoming_count` | 0.0428 | 0.0342 | 0.0000 |
| 7 | `outgoing_count` | 0.0417 | 0.0348 | 0.0256 |
| 8 | `suspicious_pattern_count` | 0.0391 | 0.0188 | 0.0086 |
| 9 | `max_incoming_amount` | 0.0341 | 0.0432 | 0.1213 |
| 10 | `incoming_outgoing_count_ratio` | 0.0325 | 0.0279 | 0.0196 |
| 11 | `avg_transaction_amount` | 0.0311 | 0.0420 | 0.0228 |
| 12 | `avg_outgoing_amount` | 0.0263 | 0.0373 | 0.0293 |
| 13 | `amount_std` | 0.0252 | 0.0569 | 0.0091 |
| 14 | `max_outgoing_amount` | 0.0241 | 0.0278 | 0.0073 |
| 15 | `total_sent` | 0.0226 | 0.0274 | 0.0328 |
| 16 | `rapid_movement_count` | 0.0223 | 0.0066 | 0.0000 |
| 17 | `avg_incoming_amount` | 0.0216 | 0.0412 | 0.0185 |
| 18 | `temporal_cycle_count` | 0.0216 | 0.0005 | 0.0000 |
| 19 | `turnover_ratio` | 0.0213 | 0.0257 | 0.0092 |
| 20 | `min_inter_tx_gap` | 0.0211 | 0.0259 | 0.0050 |
| 21 | `net_flow` | 0.0199 | 0.0270 | 0.0123 |
| 22 | `active_time_span` | 0.0198 | 0.0266 | 0.0208 |
| 23 | `pass_through_ratio` | 0.0197 | 0.0235 | 0.0043 |
| 24 | `rapid_movement_ratio` | 0.0194 | 0.0105 | 0.0089 |
| 25 | `total_received` | 0.0193 | 0.0301 | 0.0164 |
| 26 | `transaction_frequency` | 0.0180 | 0.0360 | 0.0190 |
| 27 | `total_transaction_value` | 0.0178 | 0.0255 | 0.0158 |
| 28 | `unique_senders` | 0.0145 | 0.0192 | 0.0000 |
| 29 | `in_degree` | 0.0112 | 0.0183 | 0.0000 |
| 30 | `degree_centrality` | 0.0079 | 0.0257 | 0.0000 |
