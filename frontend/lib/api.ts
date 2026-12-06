export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") ||
  "http://127.0.0.1:8000";

export interface AccountRecord {
  account_id: string;
  name: string;
  account_type: string;
  risk_score: number;
  risk_category: string;
  investigation_status: string;
  ml_probability: number;
  total_volume: number;
  transaction_count: number;
  incoming_amount: number;
  outgoing_amount: number;
  connected_accounts: number;
  suspicious_pattern_count: number;
}

export interface TransactionRecord {
  transaction_id: string;
  date: string;
  timestamp: number | string;
  sender: string;
  receiver: string;
  amount: number;
  transaction_type: "Incoming" | "Outgoing" | "Transfer" | string;
}

export interface ShapFeatureContribution {
  feature: string;
  label: string;
  value: number;
  attribution: number;
  direction: "increases_risk" | "reduces_risk" | string;
}

export interface AccountRiskResponse {
  account_id: string;
  risk_score: number;
  risk_category: string;
  investigation_status: string;
  behavioural_features: Record<string, number | null>;
  ml_prediction: {
    model_used: string;
    fraud_probability: number;
    threshold: number;
    binary_prediction: number;
    ml_risk_status: string;
  };
  risk_components: {
    ml_probability_score: number;
    behavioural_velocity_score: number;
    graph_topology_score: number;
  };
  graph_indicators: Record<string, number | boolean>;
  reasons: string[];
  important_contributing_features: ShapFeatureContribution[];
  explanation_method: string;
  disclaimer: string;
}

export interface AccountFeaturesResponse {
  account_id: string;
  features: Record<string, number | null>;
  rapid_transaction_indicator: boolean;
  indicator_note: string;
}

export interface ActivityBucket {
  label: string;
  transaction_count: number;
  total_amount: number;
}

export interface DashboardStatsResponse {
  total_accounts: number;
  total_transactions: number;
  high_risk_accounts: number;
  critical_risk_accounts: number;
  medium_risk_accounts: number;
  low_risk_accounts: number;
  reviewed_accounts?: number;
  pending_review_accounts?: number;
  risk_distribution: Record<string, number>;
  status_distribution?: Record<string, number>;
  activity_buckets: ActivityBucket[];
}

export interface StatusUpdateResponse {
  account_id: string;
  investigation_status: string;
  updated_at: string;
  note?: string | null;
  persisted: boolean;
  account: AccountRecord;
}

export interface AccountNetworkResponse {
  account_id: string;
  node_count: number;
  edge_count: number;
  sankey: {
    nodes: Array<{ id: string; name: string; index: number }>;
    node_labels: string[];
    links: Array<{
      source: number;
      target: number;
      source_id: string;
      target_id: string;
      value: number;
      transaction_count: number;
      transaction_ids: string[];
    }>;
  };
  transactions: TransactionRecord[];
}

export interface GraphSummaryResponse {
  summary: {
    total_nodes?: number;
    total_multigraph_edges?: number;
    total_simple_directed_edges?: number;
    two_cycles_detected?: number;
    three_cycles_detected?: number;
    accounts_in_suspicious_cycles?: number;
    suspicious_fan_in_accounts?: number;
    suspicious_fan_out_accounts?: number;
    rapid_movement_accounts?: number;
    accounts_with_any_suspicious_pattern?: number;
  };
  top_flagged_accounts: AccountRecord[];
}

async function apiFetch<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (errBody && typeof errBody.detail === "string") {
        detail = errBody.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }

  return (await response.json()) as T;
}

export async function fetchAccounts(params?: {
  limit?: number;
  offset?: number;
  search?: string;
  risk_category?: string;
  reviewed_only?: boolean;
}): Promise<AccountRecord[]> {
  const qs = new URLSearchParams();
  if (params?.limit !== undefined) qs.set("limit", String(params.limit));
  if (params?.offset !== undefined) qs.set("offset", String(params.offset));
  if (params?.search) qs.set("search", params.search);
  if (params?.risk_category && params.risk_category !== "All") {
    qs.set("risk_category", params.risk_category);
  }
  if (params?.reviewed_only) {
    qs.set("reviewed_only", "true");
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return apiFetch<AccountRecord[]>(`/accounts${suffix}`);
}

export async function fetchAccount(accountId: string): Promise<AccountRecord> {
  return apiFetch<AccountRecord>(`/accounts/${encodeURIComponent(accountId)}`);
}

export async function fetchDashboardStats(): Promise<DashboardStatsResponse> {
  return apiFetch<DashboardStatsResponse>("/stats");
}

export async function fetchAccountTransactions(
  accountId: string,
  limit = 200,
  transactionType: string = "All"
): Promise<TransactionRecord[]> {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (transactionType && transactionType !== "All") {
    qs.set("transaction_type", transactionType);
  }
  return apiFetch<TransactionRecord[]>(
    `/accounts/${encodeURIComponent(accountId)}/transactions?${qs.toString()}`
  );
}

export async function updateAccountStatus(
  accountId: string,
  status: string,
  note?: string
): Promise<StatusUpdateResponse> {
  const response = await fetch(
    `${API_BASE_URL}/accounts/${encodeURIComponent(accountId)}/status`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({ status, note: note || undefined }),
    }
  );

  if (!response.ok) {
    let detail = `Status update failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (errBody && typeof errBody.detail === "string") {
        detail = errBody.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }

  return (await response.json()) as StatusUpdateResponse;
}

export async function fetchAccountFeatures(
  accountId: string
): Promise<AccountFeaturesResponse> {
  return apiFetch<AccountFeaturesResponse>(
    `/accounts/${encodeURIComponent(accountId)}/features`
  );
}

export async function fetchAccountRisk(
  accountId: string
): Promise<AccountRiskResponse> {
  return apiFetch<AccountRiskResponse>(
    `/accounts/${encodeURIComponent(accountId)}/risk`
  );
}

export async function fetchAccountNetwork(
  accountId: string,
  limit = 50
): Promise<AccountNetworkResponse> {
  return apiFetch<AccountNetworkResponse>(
    `/accounts/${encodeURIComponent(accountId)}/network?limit=${limit}`
  );
}

export async function fetchGraphSummary(): Promise<GraphSummaryResponse> {
  return apiFetch<GraphSummaryResponse>("/graph/summary");
}
