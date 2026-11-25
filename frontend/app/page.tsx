
"use client";
import { useEffect, useState } from "react";

type Account = {
  id: string;
  name: string;
  amount: number;
  transactions: number;
  risk: number;
  status: string;
  incoming: number;
  outgoing: number;
  connections: number;
};

type Transaction = {
  id: string;
  date: string;
  type: "Incoming" | "Outgoing";
  from: string;
  amount: number;
  flag: string;
};

const initialAccounts: Account[] = [
  {
    id: "MM-1024",
    name: "Account 1024",
    amount: 245000,
    transactions: 48,
    risk: 96,
    status: "Under Review",
    incoming: 245000,
    outgoing: 231000,
    connections: 18,
  },
  {
    id: "MM-1089",
    name: "Account 1089",
    amount: 182500,
    transactions: 32,
    risk: 84,
    status: "Under Review",
    incoming: 182500,
    outgoing: 176000,
    connections: 14,
  },
  {
    id: "MM-1106",
    name: "Account 1106",
    amount: 76200,
    transactions: 19,
    risk: 67,
    status: "Under Review",
    incoming: 76200,
    outgoing: 62000,
    connections: 9,
  },
  {
    id: "MM-1142",
    name: "Account 1142",
    amount: 28400,
    transactions: 12,
    risk: 28,
    status: "Cleared",
    incoming: 28400,
    outgoing: 19000,
    connections: 4,
  },
];

const demoTransactions: Transaction[] = [
  {
    id: "TX-9001",
    date: "14 Oct 2026, 10:42",
    type: "Incoming",
    from: "Account 2041",
    amount: 45000,
    flag: "Large transfer",
  },
  {
    id: "TX-9002",
    date: "14 Oct 2026, 10:49",
    type: "Outgoing",
    from: "Account 3018",
    amount: 42000,
    flag: "Rapid transfer",
  },
  {
    id: "TX-9003",
    date: "14 Oct 2026, 11:03",
    type: "Incoming",
    from: "Account 2077",
    amount: 32000,
    flag: "Multiple sources",
  },
  {
    id: "TX-9004",
    date: "14 Oct 2026, 11:11",
    type: "Outgoing",
    from: "Account 4029",
    amount: 30000,
    flag: "Rapid transfer",
  },
  {
    id: "TX-9005",
    date: "14 Oct 2026, 12:20",
    type: "Incoming",
    from: "Account 2092",
    amount: 18000,
    flag: "New connection",
  },
];

const navItems = [
  { name: "Dashboard", icon: "▦" },
  { name: "Suspicious Accounts", icon: "◎" },
  { name: "Transaction Network", icon: "⌘" },
  { name: "Investigation History", icon: "◷" },
];

function money(amount: number) {
  return "₹" + amount.toLocaleString("en-IN");
}

export default function Home() {
  const [accounts, setAccounts] = useState<Account[]>(initialAccounts);
  const [activeNav, setActiveNav] = useState("Dashboard");
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [selected, setSelected] = useState<Account | null>(null);
  const [notice, setNotice] = useState("");
  useEffect(() => {
    async function fetchAccounts() {
      try {
        const response = await fetch("http://127.0.0.1:8000/accounts");

        if (!response.ok) {
          throw new Error("Failed to fetch accounts");
        }

        const data = await response.json();

        const formattedAccounts: Account[] = data.map((item: any) => ({
          id: item.account_id,
          name: item.name,
          amount: 0,
          transactions: 0,
          risk: item.risk_score,
          status: "Under Review",
          incoming: 0,
          outgoing: 0,
          connections: 0,
        }));

        setAccounts(formattedAccounts);
      } catch (error) {
        console.error("Backend connection error:", error);
      }
    }

    fetchAccounts();
  }, []);
  function openAccount(account: Account) {
    setSelected(account);
    setNotice("");
  }

  function updateStatus(id: string, status: string) {
    setAccounts((current) =>
      current.map((account) =>
        account.id === id ? { ...account, status } : account
      )
    );

    setSelected((current) =>
      current?.id === id ? { ...current, status } : current
    );

    setNotice(`${id} status changed to "${status}".`);
  }

  const filteredAccounts = accounts.filter((account) => {
    const matchesSearch =
      account.id.toLowerCase().includes(search.toLowerCase()) ||
      account.name.toLowerCase().includes(search.toLowerCase());

    const matchesRisk =
      riskFilter === "All" ||
      (riskFilter === "High Risk" && account.risk >= 80) ||
      (riskFilter === "Medium Risk" &&
        account.risk >= 50 &&
        account.risk < 80) ||
      (riskFilter === "Low Risk" && account.risk < 50);

    const matchesPage =
      activeNav !== "Suspicious Accounts" || account.risk >= 50;

    const matchesHistory =
      activeNav !== "Investigation History" ||
      account.status !== "Under Review";

    return (
      matchesSearch && matchesRisk && matchesPage && matchesHistory
    );
  });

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
              <p className="text-xs text-slate-500">
                Financial Intelligence
              </p>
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
              <span className="mr-2 text-emerald-400">●</span>
              Frontend Running
            </p>
            <p className="text-xs text-slate-400">Demo environment</p>
            <p className="mt-2 text-xs text-amber-400">
              Sample data only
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
              <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-300">
                DEMO MODE
              </span>
              <div className="flex h-10 w-10 items-center justify-center rounded-full bg-blue-500/20 font-semibold text-blue-300">
                MM
              </div>
            </div>
          </header>

          <div className="p-5 md:p-8">
            {notice && (
              <div className="mb-5 rounded-xl border border-blue-500/30 bg-blue-500/10 p-3 text-sm text-blue-200">
                {notice}
              </div>
            )}

            {selected ? (
              <Investigation
                key={selected.id}
                account={selected}
                onBack={() => setSelected(null)}
                onStatusChange={(status) =>
                  updateStatus(selected.id, status)
                }
              />
            ) : activeNav === "Transaction Network" ? (
              <NetworkView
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
                      ? "Monitor account activity and investigate potential risks."
                      : activeNav === "Suspicious Accounts"
                      ? "Review accounts with elevated demonstration risk scores."
                      : "Review investigation decisions and account statuses."}
                  </p>
                </div>

                {activeNav === "Dashboard" && (
                  <>
                    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                      <StatCard
                        title="Accounts Monitored"
                        value="1,284"
                        icon="◎"
                        color="blue"
                      />
                      <StatCard
                        title="High-Risk Accounts"
                        value="24"
                        icon="⚠"
                        color="red"
                      />
                      <StatCard
                        title="Under Investigation"
                        value={String(
                          accounts.filter(
                            (a) => a.status === "Under Review"
                          ).length
                        )}
                        icon="⌕"
                        color="amber"
                      />
                      <StatCard
                        title="Reviewed Accounts"
                        value={String(
                          accounts.filter(
                            (a) => a.status !== "Under Review"
                          ).length
                        )}
                        icon="✓"
                        color="green"
                      />
                    </div>

                    <div className="mt-7 grid gap-5 xl:grid-cols-3">
                      <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-5 xl:col-span-2">
                        <h3 className="font-semibold">
                          Transaction Activity
                        </h3>
                        <p className="mt-1 text-xs text-slate-500">
                          Illustrative weekly activity — not live bank data
                        </p>

                        <div className="mt-7 flex h-48 items-end gap-3 sm:gap-5">
                          {[42, 65, 48, 82, 58, 95, 70].map(
                            (height, index) => (
                              <div
                                key={index}
                                className="flex h-full flex-1 flex-col items-center justify-end gap-3"
                              >
                                <div className="flex h-full w-full items-end">
                                  <div
                                    className="w-full rounded-t-md bg-gradient-to-t from-blue-600 to-cyan-400"
                                    style={{ height: `${height}%` }}
                                  />
                                </div>
                                <span className="text-xs text-slate-500">
                                  {["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][index]}
                                </span>
                              </div>
                            )
                          )}
                        </div>
                      </div>

                      <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-5">
                        <h3 className="font-semibold">Risk Distribution</h3>
                        <p className="mt-1 text-xs text-slate-500">
                          Illustrative account breakdown
                        </p>

                        <div className="relative mx-auto my-7 flex h-36 w-36 items-center justify-center rounded-full border-[14px] border-slate-700">
                          <div className="absolute inset-[-14px] rotate-12 rounded-full border-[14px] border-transparent border-r-amber-400 border-t-red-500 border-b-emerald-400" />
                          <div className="text-center">
                            <p className="text-2xl font-bold">1,284</p>
                            <p className="text-xs text-slate-500">Accounts</p>
                          </div>
                        </div>

                        <div className="space-y-3 text-sm">
                          <RiskLegend color="bg-red-400" label="High risk" value="24" />
                          <RiskLegend color="bg-amber-400" label="Medium risk" value="86" />
                          <RiskLegend color="bg-emerald-400" label="Low risk" value="1,174" />
                        </div>
                      </div>
                    </div>
                  </>
                )}

                {activeNav === "Investigation History" && (
                  <div className="mb-5 rounded-xl border border-slate-800 bg-[#0d1525] p-4 text-sm text-slate-400">
                    Accounts with a status other than Under Review appear
                    here. Status changes are temporary and reset on reload.
                  </div>
                )}

                <div className="mt-7 rounded-2xl border border-slate-800 bg-[#0d1525]">
                  <div className="border-b border-slate-800 p-5">
                    <h3 className="font-semibold">
                      {activeNav === "Investigation History"
                        ? "Reviewed Accounts"
                        : "Accounts for Investigation"}
                    </h3>
                    <p className="mt-1 text-xs text-slate-500">
                      Select an account to inspect its details.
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
                            key={account.id}
                            className="transition hover:bg-slate-800/30"
                          >
                            <td className="px-5 py-4">
                              <p className="font-medium">{account.id}</p>
                              <p className="mt-1 text-xs text-slate-500">
                                {account.name}
                              </p>
                            </td>
                            <td className="px-5 py-4">
                              {money(account.amount)}
                            </td>
                            <td className="px-5 py-4">
                              {account.transactions}
                            </td>
                            <td className="px-5 py-4">
                              <div className="flex items-center gap-3">
                                <span>{account.risk}</span>
                                <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-700">
                                  <div
                                    className={`h-full rounded-full ${
                                      account.risk >= 80
                                        ? "bg-red-400"
                                        : account.risk >= 50
                                        ? "bg-amber-400"
                                        : "bg-emerald-400"
                                    }`}
                                    style={{ width: `${account.risk}%` }}
                                  />
                                </div>
                              </div>
                            </td>
                            <td className="px-5 py-4">
                              <StatusBadge status={account.status} />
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
                  Academic project · All records are fictional demo data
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
  onBack,
  onStatusChange,
}: {
  account: Account;
  onBack: () => void;
  onStatusChange: (status: string) => void;
}) {
  const [transactionFilter, setTransactionFilter] = useState("All");

  const accountTransactions = demoTransactions.filter(
    (transaction) =>
      transactionFilter === "All" ||
      transaction.type === transactionFilter
  );

  return (
    <div>
      <button
        onClick={onBack}
        className="mb-6 text-sm text-blue-400 hover:text-blue-300"
      >
        ← Back to accounts
      </button>

      <div className="mb-6 rounded-2xl border border-slate-800 bg-[#0d1525] p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-sm text-slate-400">Account ID</p>
            <h3 className="mt-1 text-2xl font-bold">{account.id}</h3>
            <p className="mt-2 text-sm text-slate-400">
              {account.name} · Demo Bank
            </p>
          </div>
          <StatusBadge status={account.status} />
        </div>

        <div className="mt-8 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <Detail label="Risk Score" value={`${account.risk}/100`} />
          <Detail label="Incoming Money" value={money(account.incoming)} />
          <Detail label="Outgoing Money" value={money(account.outgoing)} />
          <Detail label="Connected Accounts" value={String(account.connections)} />
        </div>
      </div>

      <div className="mb-6 grid gap-5 xl:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-6">
          <h3 className="text-lg font-semibold">Risk Assessment</h3>
          <p className="mt-1 text-xs text-slate-500">
            Demonstration indicators for investigator review
          </p>

          <div className="mt-5">
            <div className="mb-2 flex justify-between text-sm">
              <span className="text-slate-400">Demo risk score</span>
              <span className="font-semibold">{account.risk}/100</span>
            </div>
            <div className="h-2.5 overflow-hidden rounded-full bg-slate-700">
              <div
                className={`h-full rounded-full ${
                  account.risk >= 80
                    ? "bg-red-400"
                    : account.risk >= 50
                    ? "bg-amber-400"
                    : "bg-emerald-400"
                }`}
                style={{ width: `${account.risk}%` }}
              />
            </div>
          </div>

          <div className="mt-6 space-y-4">
            <RiskReason
              title="Rapid movement of funds"
              description="Incoming funds followed by outgoing transfers can warrant review when the timing and context are unusual."
              color="amber"
            />
            <RiskReason
              title="Multiple account connections"
              description={`This demo account lists ${account.connections} connections. Actual relationships must be verified from transaction data.`}
              color="blue"
            />
            <RiskReason
              title="Incoming versus outgoing amounts"
              description={`Incoming: ${money(account.incoming)}. Outgoing: ${money(account.outgoing)}. This difference alone does not prove suspicious activity.`}
              color="red"
            />
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0d1525] p-6">
          <h3 className="text-lg font-semibold">Investigation Actions</h3>
          <p className="mt-2 text-sm leading-6 text-slate-400">
            Review transaction evidence before classifying an account. A
            high risk score is a signal for investigation, not proof of
            criminal activity.
          </p>

          <label className="mt-6 block text-sm font-medium text-slate-300">
            Update investigation status
          </label>
          <select
            value={account.status}
            onChange={(event) => onStatusChange(event.target.value)}
            className="mt-2 w-full rounded-xl border border-slate-700 bg-[#080d18] px-4 py-3 text-sm outline-none focus:border-blue-500"
          >
            <option>Under Review</option>
            <option>Confirmed Suspicious</option>
            <option>Cleared</option>
          </select>

          <p className="mt-3 text-xs text-slate-500">
            Status changes update this dashboard temporarily. They are
            not saved to a database yet.
          </p>

          <div className="mt-6 rounded-xl border border-blue-500/20 bg-blue-500/5 p-4">
            <p className="text-sm font-semibold text-blue-300">
              Investigator Checklist
            </p>
            <ul className="mt-3 space-y-3 text-sm text-slate-300">
              <li>□ Review the transfer timeline</li>
              <li>□ Compare activity with historical behaviour</li>
              <li>□ Verify the connected accounts</li>
              <li>□ Record the reason for your decision</li>
            </ul>
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-[#0d1525]">
        <div className="border-b border-slate-800 p-5">
          <h3 className="text-lg font-semibold">Transaction History</h3>
          <p className="mt-1 text-xs text-slate-500">
            Fictional example transactions for interface testing
          </p>
        </div>

        <div className="flex flex-wrap gap-2 p-5">
          {["All", "Incoming", "Outgoing"].map((filter) => (
            <button
              key={filter}
              onClick={() => setTransactionFilter(filter)}
              className={`rounded-lg px-4 py-2 text-sm transition ${
                transactionFilter === filter
                  ? "bg-blue-500/20 text-blue-300"
                  : "border border-slate-700 text-slate-400 hover:bg-slate-800"
              }`}
            >
              {filter}
            </button>
          ))}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[650px] text-left text-sm">
            <thead className="border-y border-slate-800 text-xs uppercase text-slate-500">
              <tr>
                <th className="px-5 py-4">Transaction</th>
                <th className="px-5 py-4">Date &amp; Time</th>
                <th className="px-5 py-4">Type</th>
                <th className="px-5 py-4">Counterparty</th>
                <th className="px-5 py-4">Amount</th>
                <th className="px-5 py-4">Indicator</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {accountTransactions.map((transaction) => (
                <tr key={transaction.id} className="hover:bg-slate-800/30">
                  <td className="px-5 py-4">{transaction.id}</td>
                  <td className="px-5 py-4 text-slate-400">
                    {transaction.date}
                  </td>
                  <td className="px-5 py-4">
                    <span
                      className={
                        transaction.type === "Incoming"
                          ? "text-emerald-400"
                          : "text-orange-400"
                      }
                    >
                      {transaction.type}
                    </span>
                  </td>
                  <td className="px-5 py-4">{transaction.from}</td>
                  <td className="px-5 py-4 font-medium">
                    {money(transaction.amount)}
                  </td>
                  <td className="px-5 py-4 text-xs text-amber-300">
                    {transaction.flag}
                  </td>
                </tr>
              ))}
              {accountTransactions.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-5 py-8 text-center text-slate-500">
                    No transactions for this filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <p className="mt-5 text-xs leading-5 text-slate-500">
        The displayed transactions are fictional and are not linked to
        this account or a bank. Replace them with verified project data
        when the backend is connected.
      </p>
    </div>
  );
}

function NetworkView({
  accounts,
  onOpenAccount,
}: {
  accounts: Account[];
  onOpenAccount: (account: Account) => void;
}) {
  return (
    <div>
      <h3 className="text-2xl font-bold">Transaction Network</h3>
      <p className="mt-2 text-sm text-slate-400">
        Conceptual network preview. These are not verified transaction
        relationships.
      </p>

      <div className="mt-6 rounded-2xl border border-slate-800 bg-[#0d1525] p-5 md:p-8">
        <div className="grid gap-4 md:grid-cols-2">
          {accounts.map((account) => (
            <button
              key={account.id}
              onClick={() => onOpenAccount(account)}
              className="rounded-xl border border-slate-800 bg-[#080d18] p-5 text-left transition hover:border-blue-500/50"
            >
              <div className="mb-3 flex items-center gap-3">
                <div
                  className={`flex h-10 w-10 items-center justify-center rounded-full ${
                    account.risk >= 80
                      ? "bg-red-500/10 text-red-400"
                      : account.risk >= 50
                      ? "bg-amber-500/10 text-amber-400"
                      : "bg-emerald-500/10 text-emerald-400"
                  }`}
                >
                  ◎
                </div>
                <div>
                  <p className="font-semibold">{account.id}</p>
                  <p className="text-xs text-slate-500">{account.name}</p>
                </div>
              </div>
              <p className="text-sm text-slate-400">
                Risk score: {account.risk}/100
              </p>
              <p className="mt-2 text-sm text-slate-400">
                Listed connections: {account.connections}
              </p>
              <p className="mt-3 text-xs text-blue-400">
                Open investigation →
              </p>
            </button>
          ))}
        </div>

        <div className="mt-6 rounded-xl border border-amber-500/20 bg-amber-500/5 p-4 text-sm text-amber-200">
          Actual account connections, transfer direction, and amounts
          must come from verified transaction records.
        </div>
      </div>
    </div>
  );
}

function StatCard({
  title,
  value,
  icon,
  color,
}: {
  title: string;
  value: string;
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
        <span className={`flex h-10 w-10 items-center justify-center rounded-xl text-xl ${colors[color]}`}>
          {icon}
        </span>
      </div>
      <p className="mt-5 text-3xl font-bold">{value}</p>
      <p className="mt-2 text-xs text-slate-500">Illustrative demo metric</p>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const styles =
    status === "Confirmed Suspicious"
      ? "border-red-500/20 bg-red-500/10 text-red-400"
      : status === "Under Review"
      ? "border-amber-500/20 bg-amber-500/10 text-amber-400"
      : "border-emerald-500/20 bg-emerald-500/10 text-emerald-400";

  return (
    <span className={`inline-flex whitespace-nowrap rounded-full border px-3 py-1.5 text-xs font-medium ${styles}`}>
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
      <p className="mt-2 text-sm leading-6 text-slate-400">
        {description}
      </p>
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

