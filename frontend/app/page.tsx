"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AccountNetworkResponse,
  AccountRecord,
  AccountRiskResponse,
  DashboardStatsResponse,
  GraphSummaryResponse,
  TransactionRecord,
  fetchAccountNetwork,
  fetchAccountRisk,
  fetchAccountTransactions,
  fetchAccounts,
  fetchDashboardStats,
  fetchGraphSummary,
  updateAccountStatus,
} from "../lib/api";

const navItems = [
  { name: "Dashboard", icon: "▦" },
  { name: "Suspicious Accounts", icon: "◎" },
  { name: "Transaction Network", icon: "⌘" },
  { name: "Investigation History", icon: "◷" },
];

// API responses are checked at runtime because a malformed row must not crash
// account filtering, network cards, or investigation history.
function isAccountRecord(account: unknown): account is AccountRecord {
  if (!account || typeof account !== "object") return false;
  const record = account as Partial<AccountRecord>;
  return record.account_id != null && record.name != null;
}

function validAccountList(data: unknown): AccountRecord[] {
  return Array.isArray(data) ? data.filter(isAccountRecord) : [];
}

function money(amount: number) {
  return "₹" + amount.toLocaleString("en-IN", { maximumFractionDigits: 2 });
}

function getRiskBarColor(score: number) {
  if (score >= 75) return "bg-red-500";
  if (score >= 50) return "bg-orange-400";
  if (score >= 25) return "bg-amber-400";
  return "bg-emerald-400";
}

export default function Home() {
  const [accounts, setAccounts] = useState<AccountRecord[]>([]);
  const [reviewedAccounts, setReviewedAccounts] = useState<AccountRecord[]>([]);
  const [stats, setStats] = useState<DashboardStatsResponse | null>(null);
  const [graphSummary, setGraphSummary] = useState<GraphSummaryResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [apiError, setApiError] = useState<string | null>(null);

  const [activeNav, setActiveNav] = useState("Dashboard");
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [selected, setSelected] = useState<AccountRecord | null>(null);
  const [notice, setNotice] = useState("");
  const [statusSaving, setStatusSaving] = useState(false);

  const runFetchDashboard = useCallback(async () => {
    try {
      const [accountsData, reviewedData, statsData, graphData] = await Promise.all([
        fetchAccounts({ limit: 100 }),
        fetchAccounts({ limit: 200, reviewed_only: true }),
        fetchDashboardStats(),
        fetchGraphSummary(),
      ]);
      setAccounts(validAccountList(accountsData));
      setReviewedAccounts(validAccountList(reviewedData));
      setStats(statsData);
      setGraphSummary(graphData);
      setApiError(null);
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Unable to connect to the MoneyMule backend API.";
      setApiError(message);
    } finally {
      setIsLoading(false);
    }
  }, []);

  const handleRetry = useCallback(() => {
    setIsLoading(true);
    setApiError(null);
    void runFetchDashboard();
  }, [runFetchDashboard]);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetchAccounts({ limit: 100 }),
      fetchAccounts({ limit: 200, reviewed_only: true }),
      fetchDashboardStats(),
      fetchGraphSummary(),
    ])
      .then(([accountsData, reviewedData, statsData, graphData]) => {
        if (!active) return;
        setAccounts(validAccountList(accountsData));
        setReviewedAccounts(validAccountList(reviewedData));
        setStats(statsData);
        setGraphSummary(graphData);
        setApiError(null);
      })
      .catch((err) => {
        if (!active) return;
        const message =
          err instanceof Error
            ? err.message
            : "Unable to connect to the MoneyMule backend API.";
        setApiError(message);
      })
      .finally(() => {
        if (active) setIsLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  function openAccount(account: AccountRecord) {
    setSelected(account);
    setNotice("");
  }

  async function updateStatus(id: string, status: string) {
    setStatusSaving(true);
    try {
      const updated = await updateAccountStatus(id, status);
      const updatedAcc = updated.account;

      setAccounts((current) =>
        validAccountList(current).map((account) =>
          account.account_id === id ? updatedAcc : account
        )
      );

      setReviewedAccounts((current) => {
        const isReviewed =
          status === "Confirmed Suspicious" || status === "Cleared";
        const without = validAccountList(current).filter((a) => a.account_id !== id);
        return isReviewed ? [updatedAcc, ...without] : without;
      });

      setSelected((current) =>
        current?.account_id === id ? updatedAcc : current
      );

      const refreshedStats = await fetchDashboardStats();
      setStats(refreshedStats);
      setApiError(null);
      setNotice(
        `Account ${id} status updated to "${status}" and persisted on server.`
      );
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to update account status.";
      setNotice(`Error updating ${id}: ${message}`);
    } finally {
      setStatusSaving(false);
    }
  }

  const filteredAccounts = useMemo(() => {
    const sourceList =
      activeNav === "Investigation History" ? reviewedAccounts : accounts;
    return validAccountList(sourceList).filter((account) => {
      const accountId = String(account.account_id).toLowerCase();
      const accountName = String(account.name).toLowerCase();
      const searchTerm = search.toLowerCase();

      const matchesSearch =
        accountId.includes(searchTerm) || accountName.includes(searchTerm);

      const matchesRisk =
        riskFilter === "All" || account.risk_category === riskFilter;

      const matchesPage =
        activeNav !== "Suspicious Accounts" || Number(account.risk_score) >= 50;

      return matchesSearch && matchesRisk && matchesPage;
    });
  }, [accounts, reviewedAccounts, search, riskFilter, activeNav]);

  const maxBucketCount = useMemo(() => {
    if (!stats?.activity_buckets?.length) return 1;
    return Math.max(...stats.activity_buckets.map((b) => b.transaction_count), 1);
  }, [stats]);

  const reviewedCount = stats?.reviewed_accounts ?? reviewedAccounts.length;

  const pendingCount = useMemo(
    () =>
      accounts.filter(
        (a) =>
          a.investigation_status === "Pending Review" ||
          a.investigation_status === "Under Review"
      ).length,
    [accounts]
  );

  return (
    <main className="min-h-screen bg-[#080d18] text-slate-100">
      <div className="flex min-h-screen">
        <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-800 bg-[#0b1120] p-5 lg:flex">
          <div className="mb-10 flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-500/15 text-2xl text-blue-400">
              ◈
            </div>
            <div>
              <h1 className="text-xl font-bold">MoneyMule</h1>
              <p className="text-xs text-slate-500">Financial Intelligence</p>
            </div>
          </div>

          <p className="mb-3 px-3 text-xs uppercase tracking-widest text-slate-500">
            Workspace
          </p>

          <nav className="space-y-2">
            {navItems.map((item) => (
              <button
                key={item.name}
                onClick={() => {
                  setActiveNav(item.name);
                  setSelected(null);
                  setNotice("");
                }}
                className={`flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-sm transition ${
                  activeNav === item.name
                    ? "bg-blue-500/15 font-semibold text-blue-400"
                    : "text-slate-400 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <span className="text-lg">{item.icon}</span>
                {item.name}
              </button>
            ))}
          </nav>

          <div className="mt-auto rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <p className="mb-2 text-sm font-semibold">
              <span
                className={`mr-2 ${
                  apiError ? "text-red-400" : "text-emerald-400"
                }`}
              >
                ●
              </span>
              {apiError ? "API Disconnected" : "Live API Connected"}
            </p>
            <p className="text-xs text-slate-400">
              {stats
                ? `${stats.total_accounts.toLocaleString()} accounts indexed`
                : "Connecting to FastAPI..."}
            </p>
            <p className="mt-2 text-xs text-blue-400">
              ML + NetworkX Risk Engine
            </p>
          </div>
        </aside>

        <section className="min-w-0 flex-1">
          <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 bg-[#0b1120] px-5 py-5 md:px-8">
            <div>
              <p className="text-xs text-slate-500">
                MONEY MULE DETECTION / WORKSPACE
              </p>
              <h2 className="mt-1 text-xl font-semibold">
                {selected ? "Account Investigation" : activeNav}
              </h2>
            </div>

            <div className="flex items-center gap-3">
              <span
                className={`rounded-full border px-3 py-1.5 text-xs ${
                  apiError
                    ? "border-red-500/30 bg-red-500/10 text-red-300"
                    : "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                }`}
              >
                {apiError ? "BACKEND OFFLINE" : "LIVE ML PIPELINE"}
              </span>
              <div className="flex h-10 w-10 items-center justify-center rounded-full bg-blue-500/20 font-semibold text-blue-300">
                MM
              </div>
            </div>
          </header>

          <div className="p-5 md:p-8">
            {apiError && (
              <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-200">
                <div>
                  <p className="font-semibold">Backend Connection Error</p>
                  <p className="mt-1 text-xs text-red-300">{apiError}</p>
                </div>
                <button
                  onClick={handleRetry}
                  className="rounded-lg border border-red-400/40 px-3 py-1.5 text-xs font-medium text-red-200 hover:bg-red-500/20"
                >
                  Retry Connection
                </button>
              </div>
            )}

            {notice && (
              <div className="mb-5 rounded-xl border border-blue-500/30 bg-blue-500/10 p-3 text-sm text-blue-200">
                {notice}
              </div>
            )}

            {isLoading && !selected ? (
              <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-10 text-center text-sm text-slate-400">
                Loading account risk assessments and transaction network data...
              </div>
            ) : selected ? (
              <Investigation
                key={selected.account_id}
                account={selected}
                statusSaving={statusSaving}
                onBack={() => setSelected(null)}
                onStatusChange={(status) =>
                  void updateStatus(selected.account_id, status)
                }
              />
            ) : activeNav === "Transaction Network" ? (
              <NetworkView
                graphSummary={graphSummary}
                accounts={accounts}
                onOpenAccount={openAccount}
              />
            ) : (
              <>
                <div className="mb-7">
                  <h3 className="text-2xl font-bold">
                    {activeNav === "Dashboard"
                      ? "Investigation Overview"
                      : activeNav === "Suspicious Accounts"
                      ? "Suspicious Account Review"
                      : "Investigation History"}
                  </h3>
                  <p className="mt-2 text-sm text-slate-400">
                    {activeNav === "Dashboard"
                      ? "Monitor account activity and investigate ML + network risk signals."
                      : activeNav === "Suspicious Accounts"
                      ? "Review accounts with combined ML and graph risk scores >= 50."
                      : "Review investigation decisions recorded during this session."}
                  </p>
                </div>

                {activeNav === "Dashboard" && (
                  <>
                    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                      <StatCard
                        title="Accounts Monitored"
                        value={
                          stats
                            ? stats.total_accounts.toLocaleString()
                            : String(accounts.length)
                        }
                        subtitle={`${(stats?.total_transactions ?? 0).toLocaleString()} total transactions`}
                        icon="◎"
                        color="blue"
                      />
                      <StatCard
                        title="High & Critical Risk"
                        value={
                          stats
                            ? stats.high_risk_accounts.toLocaleString()
                            : "0"
                        }
                        subtitle={`${stats?.critical_risk_accounts ?? 0} critical priority`}
                        icon="⚠"
                        color="red"
                      />
                      <StatCard
                        title="Pending Review (Top 100)"
                        value={String(pendingCount)}
                        subtitle="Loaded review queue"
                        icon="⌕"
                        color="amber"
                      />
                      <StatCard
                        title="Reviewed Accounts"
                        value={String(reviewedCount)}
                        subtitle="Persisted cleared or confirmed"
                        icon="✓"
                        color="green"
                      />
                    </div>

                    <div className="mt-7 grid gap-5 xl:grid-cols-3">
                      <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-5 xl:col-span-2">
                        <h3 className="font-semibold">Transaction Activity</h3>
                        <p className="mt-1 text-xs text-slate-500">
                          Transfer volume across dataset time-step windows
                        </p>

                        {stats?.activity_buckets?.length ? (
                          <div className="mt-7 flex h-48 items-end gap-3 sm:gap-5">
                            {stats.activity_buckets.map((bucket) => {
                              const heightPct = Math.max(
                                8,
                                Math.round(
                                  (bucket.transaction_count / maxBucketCount) *
                                    100
                                )
                              );
                              return (
                                <div
                                  key={bucket.label}
                                  className="flex h-full flex-1 flex-col items-center justify-end gap-2"
                                >
                                  <span className="text-[11px] text-slate-400">
                                    {bucket.transaction_count.toLocaleString()}
                                  </span>
                                  <div className="flex h-full w-full items-end">
                                    <div
                                      className="w-full rounded-t-md bg-gradient-to-t from-blue-600 to-cyan-400"
                                      style={{ height: `${heightPct}%` }}
                                      title={`${bucket.label}: ${bucket.transaction_count.toLocaleString()} transfers`}
                                    />
                                  </div>
                                  <span className="text-center text-[11px] text-slate-500">
                                    {bucket.label}
                                  </span>
                                </div>
                              );
                            })}
                          </div>
                        ) : (
                          <p className="py-12 text-center text-sm text-slate-500">
                            No transaction activity data available.
                          </p>
                        )}
                      </div>

                      <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-5">
                        <h3 className="font-semibold">Risk Distribution</h3>
                        <p className="mt-1 text-xs text-slate-500">
                          Combined ML + Graph score breakdown
                        </p>

                        <div className="relative mx-auto my-7 flex h-36 w-36 items-center justify-center rounded-full border-[14px] border-slate-700">
                          <div className="absolute inset-[-14px] rotate-12 rounded-full border-[14px] border-transparent border-r-amber-400 border-t-red-500 border-b-emerald-400" />
                          <div className="text-center">
                            <p className="text-2xl font-bold">
                              {(stats?.total_accounts ?? accounts.length).toLocaleString()}
                            </p>
                            <p className="text-xs text-slate-500">Accounts</p>
                          </div>
                        </div>

                        <div className="space-y-3 text-sm">
                          <RiskLegend
                            color="bg-red-500"
                            label="Critical Risk"
                            value={String(
                              stats?.risk_distribution?.["Critical Risk"] ?? 0
                            )}
                          />
                          <RiskLegend
                            color="bg-orange-400"
                            label="High Risk"
                            value={String(
                              stats?.risk_distribution?.["High Risk"] ?? 0
                            )}
                          />
                          <RiskLegend
                            color="bg-amber-400"
                            label="Medium Risk"
                            value={String(
                              stats?.risk_distribution?.["Medium Risk"] ?? 0
                            )}
                          />
                          <RiskLegend
                            color="bg-emerald-400"
                            label="Low Risk"
                            value={String(
                              stats?.risk_distribution?.["Low Risk"] ?? 0
                            )}
                          />
                        </div>
                      </div>
                    </div>
                  </>
                )}

                {activeNav === "Investigation History" && (
                  <div className="mb-5 rounded-xl border border-slate-800 bg-[#0d1525] p-4 text-sm text-slate-400">
                    Accounts marked Confirmed Suspicious or Cleared are
                    persisted via PATCH /accounts/&#123;account_id&#125;/status
                    and survive dashboard refreshes.
                  </div>
                )}

                <div className="mt-7 rounded-2xl border border-slate-800 bg-[#0d1525]">
                  <div className="border-b border-slate-800 p-5">
                    <h3 className="font-semibold">
                      {activeNav === "Investigation History"
                        ? "Reviewed Accounts"
                        : "Accounts for Investigation (Top 100 by Risk Score)"}
                    </h3>
                    <p className="mt-1 text-xs text-slate-500">
                      Select an account to inspect ML probabilities, SHAP
                      feature drivers, and transaction history.
                    </p>
                  </div>

                  <div className="flex flex-col gap-3 p-5 md:flex-row">
                    <input
                      value={search}
                      onChange={(event) => setSearch(event.target.value)}
                      placeholder="Search account ID or name..."
                      className="min-w-0 flex-1 rounded-xl border border-slate-700 bg-[#080d18] px-4 py-3 text-sm outline-none placeholder:text-slate-600 focus:border-blue-500"
                    />

                    <select
                      value={riskFilter}
                      onChange={(event) => setRiskFilter(event.target.value)}
                      className="rounded-xl border border-slate-700 bg-[#080d18] px-4 py-3 text-sm outline-none focus:border-blue-500"
                    >
                      <option value="All">All risk levels</option>
                      <option value="Critical Risk">Critical Risk</option>
                      <option value="High Risk">High Risk</option>
                      <option value="Medium Risk">Medium Risk</option>
                      <option value="Low Risk">Low Risk</option>
                    </select>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[750px] text-left text-sm">
                      <thead className="border-y border-slate-800 bg-slate-900/40 text-xs uppercase tracking-wider text-slate-500">
                        <tr>
                          <th className="px-5 py-4 font-medium">Account</th>
                          <th className="px-5 py-4 font-medium">Volume</th>
                          <th className="px-5 py-4 font-medium">Transactions</th>
                          <th className="px-5 py-4 font-medium">Risk Score</th>
                          <th className="px-5 py-4 font-medium">Status</th>
                          <th className="px-5 py-4 font-medium">Action</th>
                        </tr>
                      </thead>

                      <tbody className="divide-y divide-slate-800/80">
                        {filteredAccounts.map((account) => (
                          <tr
                            key={account.account_id}
                            className="transition hover:bg-slate-800/30"
                          >
                            <td className="px-5 py-4">
                              <p className="font-medium">
                                {account.account_id}
                              </p>
                              <p className="mt-1 text-xs text-slate-500">
                                {account.name} · {account.risk_category}
                              </p>
                            </td>
                            <td className="px-5 py-4">
                              {money(account.total_volume)}
                            </td>
                            <td className="px-5 py-4">
                              {account.transaction_count}
                            </td>
                            <td className="px-5 py-4">
                              <div className="flex items-center gap-3">
                                <span>{account.risk_score}</span>
                                <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-700">
                                  <div
                                    className={`h-full rounded-full ${getRiskBarColor(
                                      account.risk_score
                                    )}`}
                                    style={{
                                      width: `${Math.min(
                                        100,
                                        account.risk_score
                                      )}%`,
                                    }}
                                  />
                                </div>
                              </div>
                            </td>
                            <td className="px-5 py-4">
                              <StatusBadge
                                status={account.investigation_status}
                              />
                            </td>
                            <td className="px-5 py-4">
                              <button
                                onClick={() => openAccount(account)}
                                className="rounded-lg border border-blue-500/30 px-3 py-2 text-xs font-medium text-blue-400 transition hover:bg-blue-500/10"
                              >
                                Investigate →
                              </button>
                            </td>
                          </tr>
                        ))}

                        {filteredAccounts.length === 0 && (
                          <tr>
                            <td
                              colSpan={6}
                              className="px-5 py-10 text-center text-slate-500"
                            >
                              No matching accounts found.
                            </td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>

                <p className="mt-5 text-center text-xs text-slate-600">
                  MoneyMule Risk Screening · Risk indicators support review and
                  are not proof of criminal activity
                </p>
              </>
            )}
          </div>
        </section>
      </div>
    </main>
  );
}

function Investigation({
  account,
  statusSaving,
  onBack,
  onStatusChange,
}: {
  account: AccountRecord;
  statusSaving: boolean;
  onBack: () => void;
  onStatusChange: (status: string) => void;
}) {
  const [transactionFilter, setTransactionFilter] = useState("All");
  const [txLoading, setTxLoading] = useState(false);
  const [riskDetail, setRiskDetail] = useState<AccountRiskResponse | null>(
    null
  );
  const [transactions, setTransactions] = useState<TransactionRecord[]>([]);
  const [networkData, setNetworkData] = useState<AccountNetworkResponse | null>(
    null
  );
  const [detailLoading, setDetailLoading] = useState(true);
  const [detailError, setDetailError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetchAccountRisk(account.account_id),
      fetchAccountTransactions(account.account_id, 200, "All"),
      fetchAccountNetwork(account.account_id, 50),
    ])
      .then(([riskRes, txRes, netRes]) => {
        if (!active) return;
        setRiskDetail(riskRes);
        setTransactions(txRes);
        setNetworkData(netRes);
        setDetailError(null);
      })
      .catch((err) => {
        if (!active) return;
        setDetailError(
          err instanceof Error
            ? err.message
            : "Failed to load account investigation details."
        );
      })
      .finally(() => {
        if (active) setDetailLoading(false);
      });
    return () => {
      active = false;
    };
  }, [account.account_id]);

  async function handleTransactionFilter(filter: string) {
    setTransactionFilter(filter);
    setTxLoading(true);
    try {
      const txRes = await fetchAccountTransactions(
        account.account_id,
        200,
        filter
      );
      setTransactions(txRes);
    } catch (err) {
      setDetailError(
        err instanceof Error
          ? err.message
          : "Failed to filter account transactions."
      );
    } finally {
      setTxLoading(false);
    }
  }

  const filteredTransactions = transactions.filter(
    (transaction) =>
      transactionFilter === "All" ||
      transaction.transaction_type === transactionFilter
  );

  const displayRiskScore = riskDetail?.risk_score ?? account.risk_score;
  const mlProbPct = riskDetail
    ? `${(riskDetail.ml_prediction.fraud_probability * 100).toFixed(1)}%`
    : `${(account.ml_probability * 100).toFixed(1)}%`;

  return (
    <div>
      <button
        onClick={onBack}
        className="mb-6 text-sm text-blue-400 hover:text-blue-300"
      >
        ← Back to accounts
      </button>

      {detailError && (
        <div className="mb-6 rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-200">
          {detailError}
        </div>
      )}

      <div className="mb-6 rounded-2xl border border-slate-800 bg-[#0d1525] p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-sm text-slate-400">Account ID</p>
            <h3 className="mt-1 text-2xl font-bold">{account.account_id}</h3>
            <p className="mt-2 text-sm text-slate-400">
              {account.name} · {account.account_type} ·{" "}
              {riskDetail?.risk_category ?? account.risk_category}
            </p>
          </div>
          <StatusBadge status={account.investigation_status} />
        </div>

        <div className="mt-8 grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
          <Detail label="Combined Risk Score" value={`${displayRiskScore}/100`} />
          <Detail label="ML Fraud Probability" value={mlProbPct} />
          <Detail label="Incoming Money" value={money(account.incoming_amount)} />
          <Detail label="Outgoing Money" value={money(account.outgoing_amount)} />
          <Detail
            label="Connected Accounts"
            value={String(account.connected_accounts)}
          />
        </div>
      </div>

      {detailLoading ? (
        <div className="mb-6 rounded-2xl border border-slate-800 bg-[#0d1525] p-8 text-center text-sm text-slate-400">
          Computing SHAP feature attributions and loading transactions...
        </div>
      ) : (
        <>
          <div className="mb-6 grid gap-5 xl:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-6">
              <h3 className="text-lg font-semibold">
                Explainable Risk Assessment
              </h3>
              <p className="mt-1 text-xs text-slate-500">
                {riskDetail?.explanation_method ?? "ML + Graph Risk Engine"}
              </p>

              <div className="mt-5">
                <div className="mb-2 flex justify-between text-sm">
                  <span className="text-slate-400">Combined risk score</span>
                  <span className="font-semibold">{displayRiskScore}/100</span>
                </div>
                <div className="h-2.5 overflow-hidden rounded-full bg-slate-700">
                  <div
                    className={`h-full rounded-full ${getRiskBarColor(
                      displayRiskScore
                    )}`}
                    style={{ width: `${Math.min(100, displayRiskScore)}%` }}
                  />
                </div>
              </div>

              {riskDetail && (
                <div className="mt-5 grid grid-cols-3 gap-3 text-center text-xs">
                  <div className="rounded-lg border border-slate-800 bg-[#080d18] p-3">
                    <p className="text-slate-500">ML Score (50%)</p>
                    <p className="mt-1 text-sm font-semibold text-blue-300">
                      {riskDetail.risk_components.ml_probability_score}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#080d18] p-3">
                    <p className="text-slate-500">Behavioural (25%)</p>
                    <p className="mt-1 text-sm font-semibold text-amber-300">
                      {riskDetail.risk_components.behavioural_velocity_score}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#080d18] p-3">
                    <p className="text-slate-500">Graph (25%)</p>
                    <p className="mt-1 text-sm font-semibold text-red-300">
                      {riskDetail.risk_components.graph_topology_score}
                    </p>
                  </div>
                </div>
              )}

              <div className="mt-6 space-y-3">
                {(riskDetail?.reasons ?? []).map((reason, idx) => (
                  <RiskReason
                    key={idx}
                    title={`Risk Indicator ${idx + 1}`}
                    description={reason}
                    color={
                      idx === 0 ? "red" : idx === 1 ? "amber" : "blue"
                    }
                  />
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-6">
              <h3 className="text-lg font-semibold">
                SHAP Drivers &amp; Investigation Actions
              </h3>
              <p className="mt-2 text-sm leading-6 text-slate-400">
                {riskDetail?.disclaimer ??
                  "A high risk score is a signal for investigation, not proof of criminal activity."}
              </p>

              {riskDetail?.important_contributing_features?.length ? (
                <div className="mt-5 space-y-2">
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Top Contributing Features
                  </p>
                  {riskDetail.important_contributing_features.map((feat) => (
                    <div
                      key={feat.feature}
                      className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#080d18] px-3 py-2 text-xs"
                    >
                      <div>
                        <span className="font-medium text-slate-200">
                          {feat.label}
                        </span>
                        <span className="ml-2 text-slate-500">
                          ({feat.value})
                        </span>
                      </div>
                      <span
                        className={
                          feat.direction === "increases_risk"
                            ? "font-semibold text-red-400"
                            : "font-semibold text-emerald-400"
                        }
                      >
                        {feat.attribution >= 0 ? "+" : ""}
                        {feat.attribution.toFixed(3)}
                      </span>
                    </div>
                  ))}
                </div>
              ) : null}

              <label className="mt-6 block text-sm font-medium text-slate-300">
                Update investigation status{" "}
                {statusSaving && (
                  <span className="ml-2 text-xs text-blue-400">Saving...</span>
                )}
              </label>
              <select
                value={account.investigation_status}
                disabled={statusSaving}
                onChange={(event) => onStatusChange(event.target.value)}
                className="mt-2 w-full rounded-xl border border-slate-700 bg-[#080d18] px-4 py-3 text-sm outline-none focus:border-blue-500 disabled:opacity-60"
              >
                <option>Pending Review</option>
                <option>Under Review</option>
                <option>Confirmed Suspicious</option>
                <option>Cleared</option>
              </select>

              {networkData && (
                <div className="mt-6 rounded-xl border border-blue-500/20 bg-blue-500/5 p-4 text-xs text-slate-300">
                  <p className="font-semibold text-blue-300">
                    1-Hop Ego Network Summary
                  </p>
                  <p className="mt-1">
                    Connected nodes: {networkData.node_count} · Sampled edges:{" "}
                    {networkData.edge_count} · Sankey links:{" "}
                    {networkData.sankey.links.length}
                  </p>
                  {networkData.sankey.links.length > 0 && (
                    <div className="mt-3 space-y-1.5 border-t border-blue-500/20 pt-3">
                      {networkData.sankey.links.slice(0, 5).map((link, idx) => (
                        <div
                          key={`${link.source_id}-${link.target_id}-${idx}`}
                          className="flex items-center justify-between text-[11px] text-slate-400"
                        >
                          <span>
                            {link.source_id} → {link.target_id} (
                            {link.transaction_count} tx)
                          </span>
                          <span className="font-medium text-slate-200">
                            {money(link.value)}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0d1525]">
            <div className="border-b border-slate-800 p-5">
              <h3 className="text-lg font-semibold">Transaction History</h3>
              <p className="mt-1 text-xs text-slate-500">
                Verified transfers involving account {account.account_id}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 p-5">
              {["All", "Incoming", "Outgoing"].map((filter) => (
                <button
                  key={filter}
                  onClick={() => void handleTransactionFilter(filter)}
                  className={`rounded-lg px-4 py-2 text-sm transition ${
                    transactionFilter === filter
                      ? "bg-blue-500/20 text-blue-300"
                      : "border border-slate-700 text-slate-400 hover:bg-slate-800"
                  }`}
                >
                  {filter}
                </button>
              ))}
              {txLoading && (
                <span className="ml-2 text-xs text-slate-400">
                  Filtering...
                </span>
              )}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[650px] text-left text-sm">
                <thead className="border-y border-slate-800 text-xs uppercase text-slate-500">
                  <tr>
                    <th className="px-5 py-4">Transaction</th>
                    <th className="px-5 py-4">Time Step</th>
                    <th className="px-5 py-4">Type</th>
                    <th className="px-5 py-4">Sender</th>
                    <th className="px-5 py-4">Receiver</th>
                    <th className="px-5 py-4">Amount</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {filteredTransactions.map((transaction) => (
                    <tr
                      key={transaction.transaction_id}
                      className="hover:bg-slate-800/30"
                    >
                      <td className="px-5 py-4">
                        {transaction.transaction_id}
                      </td>
                      <td className="px-5 py-4 text-slate-400">
                        {transaction.date}
                      </td>
                      <td className="px-5 py-4">
                        <span
                          className={
                            transaction.transaction_type === "Incoming"
                              ? "text-emerald-400"
                              : "text-orange-400"
                          }
                        >
                          {transaction.transaction_type}
                        </span>
                      </td>
                      <td className="px-5 py-4">{transaction.sender}</td>
                      <td className="px-5 py-4">{transaction.receiver}</td>
                      <td className="px-5 py-4 font-medium">
                        {money(transaction.amount)}
                      </td>
                    </tr>
                  ))}
                  {filteredTransactions.length === 0 && (
                    <tr>
                      <td
                        colSpan={6}
                        className="px-5 py-8 text-center text-slate-500"
                      >
                        No transactions found for this account/filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function NetworkView({
  graphSummary,
  accounts,
  onOpenAccount,
}: {
  graphSummary: GraphSummaryResponse | null;
  accounts: AccountRecord[];
  onOpenAccount: (account: AccountRecord) => void;
}) {
  const s = graphSummary?.summary;
  const hasFlaggedAccounts = Boolean(graphSummary?.top_flagged_accounts?.length);
  const flaggedAccountSource = hasFlaggedAccounts
    ? graphSummary?.top_flagged_accounts
    : accounts;
  const validFlaggedAccounts = validAccountList(flaggedAccountSource);
  const flaggedAccounts = hasFlaggedAccounts
    ? validFlaggedAccounts
    : validFlaggedAccounts.slice(0, 8);

  return (
    <div>
      <h3 className="text-2xl font-bold">Transaction Network</h3>
      <p className="mt-2 text-sm text-slate-400">
        NetworkX graph analysis indicators across the cleaned transaction
        graph.
      </p>

      {s && (
        <div className="mt-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <StatCard
            title="Graph Nodes / Edges"
            value={(s.total_nodes ?? 0).toLocaleString()}
            subtitle={`${(s.total_multigraph_edges ?? 0).toLocaleString()} directed transfers`}
            icon="⌘"
            color="blue"
          />
          <StatCard
            title="Suspicious Fan-In Hubs"
            value={(s.suspicious_fan_in_accounts ?? 0).toLocaleString()}
            subtitle="Multi-sender aggregation"
            icon="⇣"
            color="red"
          />
          <StatCard
            title="Suspicious Fan-Out Hubs"
            value={(s.suspicious_fan_out_accounts ?? 0).toLocaleString()}
            subtitle="Rapid fund dispersion"
            icon="⇡"
            color="amber"
          />
          <StatCard
            title="Temporal Cycles"
            value={(s.accounts_in_suspicious_cycles ?? 0).toLocaleString()}
            subtitle={`${s.two_cycles_detected ?? 0} 2-cycles · ${s.three_cycles_detected ?? 0} 3-cycles`}
            icon="↻"
            color="red"
          />
        </div>
      )}

      <div className="mt-6 rounded-2xl border border-slate-800 bg-[#0d1525] p-5 md:p-8">
        <div className="grid gap-4 md:grid-cols-2">
          {flaggedAccounts.map((account) => (
            <button
              key={account.account_id}
              onClick={() => onOpenAccount(account)}
              className="rounded-xl border border-slate-800 bg-[#080d18] p-5 text-left transition hover:border-blue-500/50"
            >
              <div className="mb-3 flex items-center gap-3">
                <div
                  className={`flex h-10 w-10 items-center justify-center rounded-full ${
                    account.risk_score >= 75
                      ? "bg-red-500/10 text-red-400"
                      : account.risk_score >= 50
                      ? "bg-amber-500/10 text-amber-400"
                      : "bg-emerald-500/10 text-emerald-400"
                  }`}
                >
                  ◎
                </div>
                <div>
                  <p className="font-semibold">{account.account_id}</p>
                  <p className="text-xs text-slate-500">
                    {account.risk_category} · {account.suspicious_pattern_count}{" "}
                    graph pattern(s)
                  </p>
                </div>
              </div>
              <p className="text-sm text-slate-400">
                Risk score: {account.risk_score}/100 (ML prob:{" "}
                {(account.ml_probability * 100).toFixed(1)}%)
              </p>
              <p className="mt-2 text-sm text-slate-400">
                Connected accounts: {account.connected_accounts}
              </p>
              <p className="mt-3 text-xs text-blue-400">
                Open investigation →
              </p>
            </button>
          ))}
        </div>

        <div className="mt-6 rounded-xl border border-amber-500/20 bg-amber-500/5 p-4 text-sm text-amber-200">
          Graph indicators highlight structural patterns (fan-in, fan-out,
          cycles, rapid movement) for human investigation and do not prove
          illicit intent on their own.
        </div>
      </div>
    </div>
  );
}

function StatCard({
  title,
  value,
  subtitle,
  icon,
  color,
}: {
  title: string;
  value: string;
  subtitle?: string;
  icon: string;
  color: "blue" | "red" | "amber" | "green";
}) {
  const colors = {
    blue: "bg-blue-500/10 text-blue-400",
    red: "bg-red-500/10 text-red-400",
    amber: "bg-amber-500/10 text-amber-400",
    green: "bg-emerald-500/10 text-emerald-400",
  };

  return (
    <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-5 transition hover:border-slate-700">
      <div className="flex items-start justify-between">
        <p className="text-sm text-slate-400">{title}</p>
        <span
          className={`flex h-10 w-10 items-center justify-center rounded-xl text-xl ${colors[color]}`}
        >
          {icon}
        </span>
      </div>
      <p className="mt-5 text-3xl font-bold">{value}</p>
      <p className="mt-2 text-xs text-slate-500">
        {subtitle ?? "Live dataset metric"}
      </p>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const styles =
    status === "Confirmed Suspicious"
      ? "border-red-500/20 bg-red-500/10 text-red-400"
      : status === "Under Review" || status === "Pending Review"
      ? "border-amber-500/20 bg-amber-500/10 text-amber-400"
      : "border-emerald-500/20 bg-emerald-500/10 text-emerald-400";

  return (
    <span
      className={`inline-flex whitespace-nowrap rounded-full border px-3 py-1.5 text-xs font-medium ${styles}`}
    >
      <span className="mr-2">●</span>
      {status}
    </span>
  );
}

function Detail({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#080d18] p-4">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-2 break-words text-lg font-semibold">{value}</p>
    </div>
  );
}

function RiskReason({
  title,
  description,
  color,
}: {
  title: string;
  description: string;
  color: "amber" | "blue" | "red";
}) {
  const styles = {
    amber: "border-amber-500/30 bg-amber-500/5",
    blue: "border-blue-500/30 bg-blue-500/5",
    red: "border-red-500/30 bg-red-500/5",
  };

  return (
    <div className={`rounded-xl border p-4 ${styles[color]}`}>
      <p className="text-sm font-semibold">{title}</p>
      <p className="mt-2 text-sm leading-6 text-slate-400">{description}</p>
    </div>
  );
}

function RiskLegend({
  color,
  label,
  value,
}: {
  color: string;
  label: string;
  value: string;
}) {
  return (
    <div className="flex items-center justify-between">
      <div className="flex items-center gap-2 text-slate-400">
        <span className={`h-2.5 w-2.5 rounded-full ${color}`} />
        {label}
      </div>
      <span className="font-medium">{value}</span>
    </div>
  );
}