# MoneyMule: NetworkX Graph Analysis Report

## 1. Network Overview

- **Total Account Nodes:** 20,000
- **Total Directed Transfers (MultiDiGraph Edges):** 118,874
- **Unique Directed Relationships (DiGraph Edges):** 117,341

## 2. Pattern Detection Summary

| Pattern Indicator | Total Detected | Context-Filtered Suspicious Accounts |
|---|---:|---:|
| Fan-In (>= 10 unique senders) | 2,257 | 1,448 |
| Fan-Out (>= 10 unique receivers) | 2,021 | 1,895 |
| Cyclic Flow (2-cycles: 305, 3-cycles: 550) | 1,186 | 312 |
| Rapid Fund Movement (gap <= 2 steps) | - | 786 |
| Any Suspicious Pattern | - | 3,109 |

## 3. Interpretation Principle

High degree, fan-in/fan-out structure, or cycle membership alone does not establish fraud.
Patterns are combined with pass-through velocity and rapid forwarding context to prioritize accounts for investigation.

## 4. Top Accounts by Graph Risk Indicators

| nodeid | in_degree | out_degree | temporal_cycles | rapid_movement_count | suspicious_patterns | graph_risk_score |
|---:|---:|---:|---:|---:|---:|---:|
| 9998 | 173 | 202 | 0 | 180 | 4 | 1.0000 |
| 9999 | 158 | 203 | 0 | 173 | 4 | 1.0000 |
| 19998 | 152 | 201 | 0 | 189 | 4 | 1.0000 |
| 19999 | 133 | 200 | 0 | 186 | 4 | 1.0000 |
| 9989 | 127 | 102 | 1 | 90 | 4 | 1.0000 |
| 9996 | 124 | 102 | 1 | 93 | 4 | 1.0000 |
| 9987 | 125 | 101 | 0 | 85 | 4 | 1.0000 |
| 9992 | 123 | 103 | 1 | 99 | 4 | 1.0000 |
| 9995 | 123 | 101 | 0 | 94 | 4 | 1.0000 |
| 9990 | 122 | 101 | 0 | 89 | 4 | 1.0000 |
| 9997 | 116 | 102 | 0 | 84 | 4 | 1.0000 |
| 9986 | 115 | 101 | 0 | 67 | 4 | 1.0000 |
| 9991 | 116 | 102 | 0 | 95 | 4 | 1.0000 |
| 9993 | 118 | 101 | 1 | 98 | 4 | 1.0000 |
| 9994 | 116 | 101 | 0 | 98 | 4 | 1.0000 |
