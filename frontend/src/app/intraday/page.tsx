"use client";

import React, { useEffect, useState, useCallback, useMemo, Suspense } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import {
  getIntradayStatus,
  getIntradayConfig,
  getIntradayPositions,
  getIntradaySignals,
  createIntradayPosition,
  squareOffAllIntraday,
  closeIntradayPosition,
  runIntradayBacktest,
  IntradayClock,
  IntradayDayStats,
  IntradayPosition,
  IntradaySignal,
} from "@/lib/api";
import StockPickNoteTag from "../components/StockPickNoteTag";
import { cleanSymbol, formatDecimal } from "@/lib/utils";
import {
  ClockIcon,
  ShieldExclamationIcon,
  FireIcon,
  ArrowTrendingUpIcon,
  ArrowTrendingDownIcon,
  ArrowPathIcon,
  AdjustmentsHorizontalIcon,
  BriefcaseIcon,
  SparklesIcon,
  BookOpenIcon,
  BoltIcon,
  Squares2X2Icon,
  TableCellsIcon,
  MagnifyingGlassIcon,
  FunnelIcon,
} from "@heroicons/react/24/outline";

// Modular Pro Components
import SessionStageClock from "./components/SessionStageClock";
import MarketTickerRibbon from "./components/MarketTickerRibbon";
import SignalMatrixCard from "./components/SignalMatrixCard";
import ActivePositionCard from "./components/ActivePositionCard";
import TradeExecutionModal from "./components/TradeExecutionModal";
import StrategyConfigDrawer from "./components/StrategyConfigDrawer";

type TabType = "all" | "positions" | "journal" | "recommendations";
type ViewMode = "cards" | "table";

const INTRADAY_PERIOD_OPTIONS = [
  { value: "30d", label: "1 Month (30d)" },
  { value: "60d", label: "2 Months (60d)" },
  { value: "90d", label: "3 Months (90d)" },
  { value: "180d", label: "6 Months (180d)" },
  { value: "365d", label: "1 Year (365d)" },
  { value: "730d", label: "2 Years (730d)" },
];

function IntradayDashboard() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const viewParam = searchParams.get("view");

  const [activeTab, setActiveTab] = useState<TabType>("all");
  const [viewMode, setViewMode] = useState<ViewMode>("cards");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [confluenceFilter, setConfluenceFilter] = useState<number>(0); // 0 = all, 80 = >=80%, 90 = >=90%

  const [clock, setClock] = useState<IntradayClock | null>(null);
  const [stats, setStats] = useState<IntradayDayStats | null>(null);
  const [config, setConfig] = useState<any>(null);
  const [positions, setPositions] = useState<IntradayPosition[]>([]);
  const [closedPositions, setClosedPositions] = useState<IntradayPosition[]>([]);
  const [signals, setSignals] = useState<IntradaySignal[]>([]);
  const [signalsMessage, setSignalsMessage] = useState<string>("");
  const [refreshing, setRefreshing] = useState(false);
  const [squareOffLoading, setSquareOffLoading] = useState(false);
  const [showConfigDrawer, setShowConfigDrawer] = useState(false);
  const [selectedSignalForTrade, setSelectedSignalForTrade] = useState<IntradaySignal | null>(null);
  const [selectedPeriod, setSelectedPeriod] = useState("730d");
  const [runningBacktest, setRunningBacktest] = useState(false);
  const [closingPosId, setClosingPosId] = useState<string | null>(null);

  // Sync tab with URL search parameter
  useEffect(() => {
    if (viewParam === "positions") {
      setActiveTab("positions");
    } else if (viewParam === "journal") {
      setActiveTab("journal");
    } else if (viewParam === "recommendations") {
      setActiveTab("recommendations");
    } else {
      setActiveTab("all");
    }
  }, [viewParam]);

  const handleTabChange = (tab: TabType) => {
    setActiveTab(tab);
    if (tab === "all") {
      router.push("/intraday");
    } else {
      router.push(`/intraday?view=${tab}`);
    }
  };

  const loadData = useCallback(async () => {
    try {
      setRefreshing(true);
      const [statusRes, configRes, posRes, closedRes, sigRes] = await Promise.allSettled([
        getIntradayStatus(),
        getIntradayConfig(),
        getIntradayPositions("OPEN"),
        getIntradayPositions("CLOSED"),
        getIntradaySignals(),
      ]);

      if (statusRes.status === "fulfilled" && statusRes.value.status === "success") {
        setClock(statusRes.value.clock);
        setStats(statusRes.value.stats);
      }
      if (configRes.status === "fulfilled" && configRes.value.status === "success") {
        setConfig(configRes.value.config);
      }
      if (posRes.status === "fulfilled" && posRes.value.status === "success") {
        setPositions(posRes.value.positions || []);
      }
      if (closedRes.status === "fulfilled" && closedRes.value.status === "success") {
        setClosedPositions(closedRes.value.positions || []);
      }
      if (sigRes.status === "fulfilled" && sigRes.value.status === "success") {
        setSignals(sigRes.value.signals || []);
        setSignalsMessage((sigRes.value as any).message || "");
      }
    } catch {
      // Fallback cleanly
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 15000);
    return () => clearInterval(interval);
  }, [loadData]);

  const handleSquareOffAll = async () => {
    if (
      !confirm(
        "Are you sure you want to SQUARE OFF ALL active intraday positions immediately?\n\nThis will trigger market orders for all open trades."
      )
    ) {
      return;
    }
    try {
      setSquareOffLoading(true);
      await squareOffAllIntraday("Emergency square-off clicked by user");
      await loadData();
      setActiveTab("journal");
    } catch (err: any) {
      alert("Square off failed: " + (err?.message || err));
    } finally {
      setSquareOffLoading(false);
    }
  };

  const handleClosePosition = async (posId: string) => {
    if (!confirm("Close this intraday position at current market price?")) return;
    try {
      setClosingPosId(posId);
      await closeIntradayPosition(posId, "Manual square-off by user");
      await loadData();
      setActiveTab("journal");
    } catch (err: any) {
      alert("Failed to close position: " + (err?.message || err));
    } finally {
      setClosingPosId(null);
    }
  };

  const handleConfirmTradeExecution = async (sig: IntradaySignal, quantity: number) => {
    try {
      await createIntradayPosition({
        symbol: sig.symbol,
        entry_price: sig.current_price,
        quantity,
        stop_loss: sig.stop_loss,
        target_1: sig.target_1,
        target_2: sig.target_2,
        pattern: sig.pattern || "1h_orb_breakout",
        note: sig.reason || "1H ORB + VWAP + CPR confluence execution",
      });
      await loadData();
      setActiveTab("positions");
    } catch (err: any) {
      alert("Execution failed: " + (err?.message || err));
      throw err;
    }
  };

  const handleRunBacktest = async () => {
    const selOption =
      INTRADAY_PERIOD_OPTIONS.find((o) => o.value === selectedPeriod)?.label || selectedPeriod;
    if (
      !confirm(
        `Run a ${selOption} 1-Hour Intraday Ultimate Backtest with vectorbt across liquid NSE equities?\n\nNote: Backtest simulations run in isolation and do NOT create live recommendations or open positions.`
      )
    ) {
      return;
    }
    setRunningBacktest(true);
    try {
      const res = await runIntradayBacktest({ period: selectedPeriod });
      if (res.status === "success") {
        router.push(`/backtests/${res.session_id}`);
      } else {
        alert(res.error || "Failed to execute intraday backtest");
      }
    } catch (err: any) {
      alert(err?.message || "Error running intraday backtest");
    } finally {
      setRunningBacktest(false);
    }
  };

  const journalStats = useMemo(() => {
    const totalTrades = closedPositions.length;
    const winningTrades = closedPositions.filter((p) => (p.realized_pnl || 0) > 0);
    const losingTrades = closedPositions.filter((p) => (p.realized_pnl || 0) < 0);
    const winRate = totalTrades > 0 ? Math.round((winningTrades.length / totalTrades) * 100) : 0;
    const totalRealized = closedPositions.reduce((sum, p) => sum + (p.realized_pnl || 0), 0);
    return {
      totalTrades,
      winRate,
      totalRealized,
      wins: winningTrades.length,
      losses: losingTrades.length,
    };
  }, [closedPositions]);

  // Filtered signals based on symbol search and confluence score
  const filteredSignals = useMemo(() => {
    return signals.filter((sig) => {
      const sym = cleanSymbol(sig.symbol).toLowerCase();
      const q = searchQuery.toLowerCase().trim();
      if (q && !sym.includes(q)) return false;

      const score = Math.round(
        (sig.confluence_score ?? 0.85) * (sig.confluence_score <= 1 ? 100 : 1)
      );
      if (confluenceFilter > 0 && score < confluenceFilter) return false;

      return true;
    });
  }, [signals, searchQuery, confluenceFilter]);

  const getPhaseBadgeColor = (phase?: string) => {
    switch (phase) {
      case "ACTIVE_TRADING":
        return "bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-400 border-emerald-300 dark:border-emerald-800";
      case "OPENING_RANGE":
      case "OPENING_RANGE_OBSERVE":
        return "bg-amber-50 dark:bg-amber-950/60 text-amber-700 dark:text-amber-400 border-amber-300 dark:border-amber-800";
      case "SQUARE_OFF_WINDOW":
      case "SQUARE_OFF_ONLY":
        return "bg-rose-50 dark:bg-rose-950/60 text-rose-700 dark:text-rose-400 border-rose-300 dark:border-rose-800 animate-pulse";
      case "MARKET_CLOSED":
        return "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400 border-slate-300 dark:border-slate-700";
      default:
        return "bg-blue-50 dark:bg-blue-950/60 text-blue-700 dark:text-blue-400 border-blue-300 dark:border-blue-800";
    }
  };

  const formatPhaseName = (phase?: string) => {
    if (!phase) return "OFFLINE";
    return phase.replace(/_/g, " ");
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-[#0b0f17] text-slate-900 dark:text-slate-100 pb-16 transition-colors">
      {/* Top Bloomberg Financial Ticker Ribbon */}
      <MarketTickerRibbon signals={signals} />

      <div className="p-4 sm:p-6 lg:p-8 space-y-6 max-w-7xl mx-auto">
        {/* Top Header / Navigation Bar */}
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
          <div>
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-2xl bg-amber-500/10 border border-amber-500/20 flex items-center justify-center">
                <FireIcon className="w-6 h-6 text-amber-500" />
              </div>
              <div>
                <div className="flex items-center gap-2.5">
                  <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-100">
                    Intraday Pro Terminal
                  </h1>
                  <span
                    className={`px-3 py-0.5 text-xs font-semibold rounded-full border ${getPhaseBadgeColor(
                      clock?.phase
                    )}`}
                  >
                    {formatPhaseName(clock?.phase)}
                  </span>
                </div>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                  Institutional 1-Hour ORB + CPR + VWAP Confluence • 5h Max Holding • 15:15 IST Mandatory Square-Off
                </p>
              </div>
            </div>
          </div>

          {/* Action Tools */}
          <div className="flex flex-wrap items-center gap-2.5">
            {/* Quick 1H Backtest Simulator */}
            <div className="flex items-center gap-1.5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-1 rounded-xl shadow-sm">
              <select
                aria-label="Intraday Backtest Period"
                value={selectedPeriod}
                onChange={(e) => setSelectedPeriod(e.target.value)}
                disabled={runningBacktest}
                className="bg-transparent text-xs text-slate-700 dark:text-slate-300 font-medium px-2.5 py-1 rounded focus:outline-none cursor-pointer"
              >
                {INTRADAY_PERIOD_OPTIONS.map((opt) => (
                  <option
                    key={opt.value}
                    value={opt.value}
                    className="bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200"
                  >
                    {opt.label}
                  </option>
                ))}
              </select>
              <button
                onClick={handleRunBacktest}
                disabled={runningBacktest}
                className="flex items-center gap-1 px-3 py-1 bg-amber-500/10 hover:bg-amber-500/20 text-amber-600 dark:text-amber-400 rounded-lg text-xs font-semibold border border-amber-500/30 transition disabled:opacity-50"
                title="Run 1-Hour Intraday Ultimate Backtest with vectorbt for selected period"
              >
                <BoltIcon
                  className={`w-3.5 h-3.5 ${
                    runningBacktest ? "animate-spin text-amber-500" : "text-amber-500"
                  }`}
                />
                <span>{runningBacktest ? "Simulating..." : "Run 1H Backtest"}</span>
              </button>
            </div>

            <button
              onClick={() => router.push("/backtests")}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-indigo-50 hover:bg-indigo-100 dark:bg-indigo-950/40 dark:hover:bg-indigo-900/50 text-indigo-700 dark:text-indigo-300 rounded-xl text-xs font-semibold border border-indigo-200 dark:border-indigo-800 transition shadow-sm"
              title="Inspect 1H Intraday Vectorbt Backtest Sessions & Trade Journals"
            >
              <SparklesIcon className="w-3.5 h-3.5 text-indigo-500" />
              All Backtests
            </button>

            <button
              onClick={() => setShowConfigDrawer(true)}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-300 rounded-xl text-xs font-semibold border border-slate-200 dark:border-slate-800 transition shadow-sm"
            >
              <AdjustmentsHorizontalIcon className="w-3.5 h-3.5" />
              Strategy Rules
            </button>

            <button
              onClick={loadData}
              disabled={refreshing}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-300 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-800 transition shadow-sm disabled:opacity-50"
            >
              <ArrowPathIcon
                className={`w-3.5 h-3.5 ${refreshing ? "animate-spin text-blue-500" : ""}`}
              />
              Sync
            </button>

            <button
              onClick={handleSquareOffAll}
              disabled={squareOffLoading || positions.length === 0}
              className="flex items-center gap-1.5 px-3.5 py-1.5 bg-rose-50 hover:bg-rose-100 dark:bg-rose-950/40 dark:hover:bg-rose-900/60 text-rose-700 dark:text-rose-300 rounded-xl text-xs font-semibold border border-rose-300 dark:border-rose-800 transition disabled:opacity-40 disabled:cursor-not-allowed shadow-sm"
            >
              <ShieldExclamationIcon className="w-4 h-4 text-rose-500" />
              {squareOffLoading ? "Squaring Off..." : "Square Off All"}
            </button>
          </div>
        </div>

        {/* Live IST Session Stage Clock & 5-Stage Timeline */}
        <SessionStageClock />

        {/* KPI Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm">
            <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Realized Day P&L
            </span>
            <div className="mt-2 flex items-baseline gap-2">
              <span
                className={`text-2xl font-bold font-mono ${
                  (stats?.realized_pnl || 0) >= 0
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-rose-600 dark:text-rose-400"
                }`}
              >
                ₹{(stats?.realized_pnl || 0).toLocaleString("en-IN", { minimumFractionDigits: 2 })}
              </span>
            </div>
            <div className="mt-1 flex items-center justify-between">
              <p className="text-[11px] text-slate-500">Booked from closed trades</p>
              <button
                onClick={() => handleTabChange("journal")}
                className="text-[11px] text-blue-600 dark:text-blue-400 hover:underline font-medium"
              >
                Journal ({closedPositions.length}) →
              </button>
            </div>
          </div>

          <div className="bg-white dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm">
            <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Unrealized Open P&L
            </span>
            <div className="mt-2 flex items-baseline gap-2">
              <span
                className={`text-2xl font-bold font-mono ${
                  (stats?.unrealized_pnl || 0) >= 0
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-rose-600 dark:text-rose-400"
                }`}
              >
                ₹{(stats?.unrealized_pnl || 0).toLocaleString("en-IN", { minimumFractionDigits: 2 })}
              </span>
            </div>
            <p className="text-[11px] text-slate-500 mt-1">Mark-to-market live positions</p>
          </div>

          <div className="bg-white dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm">
            <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Open Positions
            </span>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-2xl font-bold font-mono text-slate-900 dark:text-slate-100">
                {stats?.open_count ?? positions.length}
              </span>
              <span className="text-xs text-slate-500">
                / {config?.risk_management?.max_positions ?? 3} Max
              </span>
            </div>
            <p className="text-[11px] text-slate-500 mt-1">
              Max risk per trade: {config?.risk_management?.risk_per_trade_pct ?? 1.0}%
            </p>
          </div>

          <div className="bg-white dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm">
            <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Next Action Deadline
            </span>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-xl font-bold font-mono text-amber-600 dark:text-amber-400">
                {clock?.phase === "ACTIVE_TRADING"
                  ? "14:45 IST (No New Entries)"
                  : clock?.phase === "SQUARE_OFF_WINDOW" || clock?.phase === "SQUARE_OFF_ONLY"
                  ? "15:15 IST (Auto Square-Off)"
                  : "09:15 IST (Market Open)"}
              </span>
            </div>
            <p className="text-[11px] text-slate-500 mt-1">Strict EOD capital preservation</p>
          </div>
        </div>

        {/* View Controls & Filter Bar */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-3 pt-2">
          {/* Navigation Filter Tabs */}
          <div className="flex items-center gap-1.5 flex-wrap">
            <button
              onClick={() => handleTabChange("all")}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-semibold transition ${
                activeTab === "all"
                  ? "bg-blue-600 text-white shadow-sm"
                  : "bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 border border-slate-200 dark:border-slate-800"
              }`}
            >
              <SparklesIcon className="w-3.5 h-3.5" />
              All Terminal
            </button>

            <button
              onClick={() => handleTabChange("positions")}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-semibold transition ${
                activeTab === "positions"
                  ? "bg-blue-600 text-white shadow-sm"
                  : "bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 border border-slate-200 dark:border-slate-800"
              }`}
            >
              <BriefcaseIcon className="w-3.5 h-3.5" />
              Active Positions ({positions.length})
            </button>

            <button
              onClick={() => handleTabChange("journal")}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-semibold transition ${
                activeTab === "journal"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 border border-slate-200 dark:border-slate-800"
              }`}
            >
              <BookOpenIcon className="w-3.5 h-3.5" />
              Trade Journal ({closedPositions.length})
            </button>

            <button
              onClick={() => handleTabChange("recommendations")}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-semibold transition ${
                activeTab === "recommendations"
                  ? "bg-amber-600 text-white shadow-sm"
                  : "bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 border border-slate-200 dark:border-slate-800"
              }`}
            >
              <FireIcon className="w-3.5 h-3.5" />
              Scanner Signals ({filteredSignals.length})
            </button>
          </div>

          {/* View Toggles & Filters */}
          <div className="flex items-center gap-2.5 flex-wrap">
            {/* Symbol Search */}
            <div className="relative">
              <MagnifyingGlassIcon className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search symbol..."
                className="pl-8 pr-3 py-1.5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl text-xs text-slate-800 dark:text-slate-200 placeholder-slate-400 focus:outline-none focus:ring-1 focus:ring-blue-500 w-36 sm:w-44 shadow-sm"
              />
            </div>

            {/* Confluence Score Filter */}
            <div className="flex items-center gap-1 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-0.5 rounded-xl shadow-sm text-xs">
              <span className="text-[10px] uppercase font-bold text-slate-400 pl-2 pr-1">Score:</span>
              {[
                { label: "All", val: 0 },
                { label: "≥80%", val: 80 },
                { label: "≥90%", val: 90 },
              ].map((opt) => (
                <button
                  key={opt.val}
                  onClick={() => setConfluenceFilter(opt.val)}
                  className={`px-2 py-1 rounded-lg font-medium text-[11px] transition ${
                    confluenceFilter === opt.val
                      ? "bg-blue-600 text-white font-semibold shadow-sm"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            {/* View Mode Switcher: Cards vs Table */}
            <div className="flex items-center bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-0.5 rounded-xl shadow-sm">
              <button
                onClick={() => setViewMode("cards")}
                className={`p-1.5 rounded-lg transition ${
                  viewMode === "cards"
                    ? "bg-blue-600 text-white shadow-sm"
                    : "text-slate-500 hover:text-slate-900 dark:hover:text-slate-200"
                }`}
                title="Card Matrix View"
              >
                <Squares2X2Icon className="w-4 h-4" />
              </button>
              <button
                onClick={() => setViewMode("table")}
                className={`p-1.5 rounded-lg transition ${
                  viewMode === "table"
                    ? "bg-blue-600 text-white shadow-sm"
                    : "text-slate-500 hover:text-slate-900 dark:hover:text-slate-200"
                }`}
                title="Pro Data Table View"
              >
                <TableCellsIcon className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>

        {/* SECTION 1: ACTIVE POSITIONS */}
        {(activeTab === "all" || activeTab === "positions") && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-emerald-500" />
                <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 uppercase tracking-wider">
                  Active Intraday Positions ({positions.length})
                </h2>
              </div>
              <span className="text-xs text-slate-500">
                Holding Time Tracker Active • Mandatory Square-Off 15:15 IST
              </span>
            </div>

            {positions.length === 0 ? (
              <div className="bg-white dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800 rounded-2xl p-8 text-center text-slate-500 dark:text-slate-400 text-sm">
                No open intraday positions right now. Qualified setups appear below for one-click paper trade execution.
              </div>
            ) : viewMode === "cards" ? (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {positions.map((pos) => (
                  <ActivePositionCard
                    key={pos._id}
                    position={pos}
                    onSquareOff={handleClosePosition}
                    closing={closingPosId === pos._id}
                  />
                ))}
              </div>
            ) : (
              <div className="bg-white dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 rounded-2xl overflow-hidden shadow-sm">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-100/80 dark:bg-slate-900/90 text-slate-600 dark:text-slate-400 uppercase font-bold border-b border-slate-200 dark:border-slate-800">
                      <tr>
                        <th className="py-3 px-4">Symbol</th>
                        <th className="py-3 px-4">Context Note</th>
                        <th className="py-3 px-4">Qty</th>
                        <th className="py-3 px-4">Entry</th>
                        <th className="py-3 px-4">Current</th>
                        <th className="py-3 px-4">Stop Loss</th>
                        <th className="py-3 px-4">Target 1 (50%)</th>
                        <th className="py-3 px-4">Target 2</th>
                        <th className="py-3 px-4">Holding Time</th>
                        <th className="py-3 px-4">Unrealized P&L</th>
                        <th className="py-3 px-4 text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800/60 text-slate-700 dark:text-slate-300">
                      {positions.map((pos) => {
                        const pnl = pos.unrealized_pnl ?? 0;
                        const isProfit = pnl >= 0;
                        return (
                          <tr
                            key={pos._id}
                            className="hover:bg-slate-50 dark:hover:bg-slate-800/30 transition"
                          >
                            <td className="py-3.5 px-4 font-bold text-slate-900 dark:text-white">
                              {cleanSymbol(pos.symbol)}
                            </td>
                            <td className="py-3.5 px-4 max-w-xs">
                              <StockPickNoteTag
                                symbol={cleanSymbol(pos.symbol)}
                                note={
                                  pos.note ||
                                  pos.reason ||
                                  `Intraday 1H ORB + VWAP execution at ₹${pos.entry_price}`
                                }
                              />
                            </td>
                            <td className="py-3.5 px-4 font-mono font-medium">{pos.quantity}</td>
                            <td className="py-3.5 px-4 font-mono font-medium">
                              ₹{pos.entry_price.toFixed(2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono font-medium">
                              ₹{(pos.current_price ?? pos.entry_price).toFixed(2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono text-rose-600 dark:text-rose-400 font-semibold">
                              ₹{pos.stop_loss.toFixed(2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono text-emerald-600 dark:text-emerald-400 font-semibold">
                              ₹{pos.target_1.toFixed(2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono text-emerald-600 dark:text-emerald-400 font-semibold">
                              ₹{pos.target_2.toFixed(2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono text-slate-500 dark:text-slate-400">
                              {pos.holding_time_elapsed || "0m"} / 5h
                            </td>
                            <td
                              className={`py-3.5 px-4 font-mono font-bold ${
                                isProfit
                                  ? "text-emerald-600 dark:text-emerald-400"
                                  : "text-rose-600 dark:text-rose-400"
                              }`}
                            >
                              {isProfit ? "+" : ""}₹{pnl.toFixed(2)}
                            </td>
                            <td className="py-3.5 px-4 text-right">
                              <button
                                onClick={() => handleClosePosition(pos._id)}
                                disabled={closingPosId === pos._id}
                                className="px-3 py-1 bg-slate-100 hover:bg-rose-100 dark:bg-slate-800 dark:hover:bg-rose-950/40 text-slate-700 hover:text-rose-700 dark:text-slate-300 dark:hover:text-rose-300 border border-slate-200 dark:border-slate-700 hover:border-rose-400 rounded-lg text-xs font-semibold transition"
                              >
                                {closingPosId === pos._id ? "Closing..." : "Square Off"}
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* SECTION 2: LIVE SCANNER SIGNALS & RECOMMENDATIONS */}
        {(activeTab === "all" || activeTab === "recommendations") && (
          <div className="space-y-4 pt-2">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-amber-500" />
                <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 uppercase tracking-wider">
                  Live Intraday Scanner Signals ({filteredSignals.length} Qualified Candidates)
                </h2>
              </div>
              <span className="text-xs text-slate-500 dark:text-slate-400">
                1-Hour ORB Breakout + Daily CPR + VWAP Confluence
              </span>
            </div>

            {filteredSignals.length === 0 ? (
              <div className="bg-white dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800 rounded-2xl p-8 text-center space-y-2">
                <div className="text-slate-700 dark:text-slate-300 font-semibold text-sm">
                  No active intraday signals matching current filters
                </div>
                <p className="text-slate-500 dark:text-slate-400 text-xs max-w-lg mx-auto">
                  {signalsMessage ||
                    "Live intraday recommendations scan liquid NSE equities strictly during live market hours (09:15 - 15:30 IST). Try clearing search filters or adjusting the confluence threshold."}
                </p>
                {(searchQuery || confluenceFilter > 0) && (
                  <button
                    onClick={() => {
                      setSearchQuery("");
                      setConfluenceFilter(0);
                    }}
                    className="mt-2 text-xs text-blue-600 dark:text-blue-400 font-semibold hover:underline"
                  >
                    Reset Filters
                  </button>
                )}
              </div>
            ) : viewMode === "cards" ? (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
                {filteredSignals.map((sig, idx) => (
                  <SignalMatrixCard
                    key={`${sig.symbol}-${idx}`}
                    signal={sig}
                    onExecute={(s) => setSelectedSignalForTrade(s)}
                  />
                ))}
              </div>
            ) : (
              <div className="bg-white dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 rounded-2xl overflow-hidden shadow-sm">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-100/80 dark:bg-slate-900/90 text-slate-600 dark:text-slate-400 uppercase font-bold border-b border-slate-200 dark:border-slate-800">
                      <tr>
                        <th className="py-3 px-4">Symbol</th>
                        <th className="py-3 px-4">Score</th>
                        <th className="py-3 px-4">Confluence Gates</th>
                        <th className="py-3 px-4">1H Entry Trigger</th>
                        <th className="py-3 px-4">Current Price</th>
                        <th className="py-3 px-4">Stop Loss (1.2x ATR)</th>
                        <th className="py-3 px-4">Target 1 / Target 2</th>
                        <th className="py-3 px-4">R:R</th>
                        <th className="py-3 px-4">Holding Rule</th>
                        <th className="py-3 px-4 text-right">Execute</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800/60 text-slate-700 dark:text-slate-300">
                      {filteredSignals.map((sig, idx) => {
                        const entryTrigger =
                          sig.entry_trigger_price || sig.orb?.orb_high || sig.current_price;
                        const score = Math.round(
                          (sig.confluence_score ?? 0.85) *
                            (sig.confluence_score <= 1 ? 100 : 1)
                        );
                        return (
                          <tr
                            key={idx}
                            className="hover:bg-slate-50 dark:hover:bg-slate-800/30 transition"
                          >
                            <td className="py-3.5 px-4 font-bold text-slate-900 dark:text-white">
                              {cleanSymbol(sig.symbol)}
                            </td>
                            <td className="py-3.5 px-4">
                              <span className="px-2 py-0.5 rounded text-[11px] font-bold bg-amber-50 dark:bg-amber-950/60 text-amber-700 dark:text-amber-400 border border-amber-200 dark:border-amber-800">
                                {score}/100
                              </span>
                            </td>
                            <td className="py-3.5 px-4">
                              <div className="flex items-center gap-1.5 flex-wrap">
                                <span
                                  className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                                    sig.current_price > (sig.orb?.orb_high || 0)
                                      ? "bg-emerald-100 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-400"
                                      : "bg-slate-100 dark:bg-slate-800 text-slate-500"
                                  }`}
                                >
                                  1H ORB
                                </span>
                                <span
                                  className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                                    sig.current_price > (sig.current_vwap || 0)
                                      ? "bg-emerald-100 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-400"
                                      : "bg-slate-100 dark:bg-slate-800 text-slate-500"
                                  }`}
                                >
                                  VWAP
                                </span>
                                <span
                                  className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                                    sig.cpr?.is_narrow
                                      ? "bg-indigo-100 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-400"
                                      : "bg-slate-100 dark:bg-slate-800 text-slate-500"
                                  }`}
                                >
                                  CPR
                                </span>
                                <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-amber-100 dark:bg-amber-950/60 text-amber-700 dark:text-amber-400">
                                  {(sig.volume_ratio || 1.8).toFixed(1)}x
                                </span>
                              </div>
                            </td>
                            <td className="py-3.5 px-4 font-mono font-bold text-blue-600 dark:text-blue-400">
                              ₹{formatDecimal(entryTrigger, 2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono font-bold text-slate-900 dark:text-slate-100">
                              ₹{formatDecimal(sig.current_price, 2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono text-rose-600 dark:text-rose-400 font-semibold">
                              ₹{formatDecimal(sig.stop_loss, 2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono text-emerald-600 dark:text-emerald-400 font-semibold">
                              ₹{formatDecimal(sig.target_1, 2)} / ₹
                              {formatDecimal(sig.target_2, 2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono font-bold text-slate-700 dark:text-slate-300">
                              1 : {sig.rr_ratio || 2.5}
                            </td>
                            <td className="py-3.5 px-4 text-slate-500 dark:text-slate-400 text-[11px]">
                              Max 5h • 15:15 IST
                            </td>
                            <td className="py-3.5 px-4 text-right">
                              <button
                                onClick={() => setSelectedSignalForTrade(sig)}
                                className="px-3 py-1 bg-blue-600 hover:bg-blue-700 active:bg-blue-800 text-white font-semibold rounded-lg text-xs transition shadow-sm"
                              >
                                Execute
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* SECTION 3: TRADE JOURNAL (CLOSED TRADES) */}
        {(activeTab === "all" || activeTab === "journal") && (
          <div className="space-y-4 pt-2">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-indigo-500" />
                <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 uppercase tracking-wider">
                  Intraday Trade Journal ({closedPositions.length} Closed Trades)
                </h2>
              </div>
              <div className="flex items-center gap-3 text-xs flex-wrap">
                <span className="text-slate-500 dark:text-slate-400">
                  Win Rate:{" "}
                  <span className="font-bold text-slate-900 dark:text-slate-100">
                    {journalStats.winRate}%
                  </span>{" "}
                  ({journalStats.wins}W / {journalStats.losses}L)
                </span>
                <span className="text-slate-300 dark:text-slate-700">•</span>
                <span className="text-slate-500 dark:text-slate-400">
                  Total Realized:{" "}
                  <span
                    className={`font-bold font-mono ${
                      journalStats.totalRealized >= 0
                        ? "text-emerald-600 dark:text-emerald-400"
                        : "text-rose-600 dark:text-rose-400"
                    }`}
                  >
                    {journalStats.totalRealized >= 0 ? "+" : ""}₹
                    {journalStats.totalRealized.toFixed(2)}
                  </span>
                </span>
              </div>
            </div>

            {closedPositions.length === 0 ? (
              <div className="bg-white dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800 rounded-2xl p-8 text-center text-slate-500 dark:text-slate-400 text-sm space-y-1">
                <div className="font-semibold text-slate-700 dark:text-slate-300">
                  No closed intraday trades in journal yet.
                </div>
                <p className="text-xs text-slate-500 max-w-md mx-auto">
                  Positions squared off manually, via stop loss / profit targets, or during the 15:15 IST mandatory square-off window are archived here.
                </p>
              </div>
            ) : (
              <div className="bg-white dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 rounded-2xl overflow-hidden shadow-sm">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-100/80 dark:bg-slate-900/90 text-slate-600 dark:text-slate-400 uppercase font-bold border-b border-slate-200 dark:border-slate-800">
                      <tr>
                        <th className="py-3 px-4">Symbol</th>
                        <th className="py-3 px-4">Setup Context</th>
                        <th className="py-3 px-4">Qty</th>
                        <th className="py-3 px-4">Entry</th>
                        <th className="py-3 px-4">Exit</th>
                        <th className="py-3 px-4">Exit Reason</th>
                        <th className="py-3 px-4">Realized P&L</th>
                        <th className="py-3 px-4">Closed Time</th>
                        <th className="py-3 px-4 text-right">Outcome</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800/60 text-slate-700 dark:text-slate-300">
                      {closedPositions.map((pos) => {
                        const pnl = pos.realized_pnl ?? 0;
                        const isProfit = pnl >= 0;
                        const pnlPct =
                          pos.entry_price > 0 && pos.exit_price
                            ? ((pos.exit_price - pos.entry_price) / pos.entry_price) * 100
                            : 0;
                        return (
                          <tr
                            key={pos._id}
                            className="hover:bg-slate-50 dark:hover:bg-slate-800/30 transition"
                          >
                            <td className="py-3.5 px-4 font-bold text-slate-900 dark:text-white">
                              <div className="flex items-center gap-1.5">
                                <span>{cleanSymbol(pos.symbol)}</span>
                                <span className="px-1.5 py-0.5 rounded text-[10px] bg-blue-100 dark:bg-blue-950/60 text-blue-700 dark:text-blue-400 border border-blue-200 dark:border-blue-800 font-bold">
                                  LONG
                                </span>
                              </div>
                            </td>
                            <td className="py-3.5 px-4 max-w-xs">
                              <StockPickNoteTag
                                symbol={cleanSymbol(pos.symbol)}
                                note={
                                  pos.note ||
                                  pos.reason ||
                                  pos.pattern ||
                                  "Intraday 1H ORB + VWAP execution"
                                }
                              />
                            </td>
                            <td className="py-3.5 px-4 font-mono font-medium">{pos.quantity}</td>
                            <td className="py-3.5 px-4 font-mono font-medium">
                              ₹{pos.entry_price.toFixed(2)}
                            </td>
                            <td className="py-3.5 px-4 font-mono font-medium">
                              ₹{(pos.exit_price ?? pos.entry_price).toFixed(2)}
                            </td>
                            <td className="py-3.5 px-4">
                              <span className="px-2 py-0.5 rounded text-[11px] bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-slate-700 font-medium">
                                {pos.exit_reason || "15:15 IST Square-Off"}
                              </span>
                            </td>
                            <td className="py-3.5 px-4 font-mono">
                              <div className="flex items-center gap-1 font-bold">
                                {isProfit ? (
                                  <ArrowTrendingUpIcon className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                                ) : (
                                  <ArrowTrendingDownIcon className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400" />
                                )}
                                <span
                                  className={
                                    isProfit
                                      ? "text-emerald-600 dark:text-emerald-400"
                                      : "text-rose-600 dark:text-rose-400"
                                  }
                                >
                                  {isProfit ? "+" : ""}₹{pnl.toFixed(2)} ({isProfit ? "+" : ""}
                                  {pnlPct.toFixed(2)}%)
                                </span>
                              </div>
                            </td>
                            <td className="py-3.5 px-4 text-slate-500 dark:text-slate-400 font-mono text-[11px]">
                              {pos.closed_at
                                ? new Date(pos.closed_at).toLocaleTimeString("en-IN", {
                                    timeZone: "Asia/Kolkata",
                                    hour: "2-digit",
                                    minute: "2-digit",
                                  }) + " IST"
                                : "15:15 IST"}
                            </td>
                            <td className="py-3.5 px-4 text-right">
                              <span
                                className={`px-2.5 py-0.5 rounded text-[10px] font-bold ${
                                  isProfit
                                    ? "bg-emerald-100 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-400 border border-emerald-300 dark:border-emerald-800"
                                    : "bg-rose-100 dark:bg-rose-950/60 text-rose-700 dark:text-rose-400 border border-rose-300 dark:border-rose-800"
                                }`}
                              >
                                {isProfit ? "PROFIT" : "LOSS"}
                              </span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Trade Execution Modal (Replaces browser prompt) */}
      <TradeExecutionModal
        signal={selectedSignalForTrade}
        isOpen={Boolean(selectedSignalForTrade)}
        onClose={() => setSelectedSignalForTrade(null)}
        onConfirm={handleConfirmTradeExecution}
      />

      {/* Strategy Configuration Specification Drawer */}
      <StrategyConfigDrawer
        isOpen={showConfigDrawer}
        onClose={() => setShowConfigDrawer(false)}
        config={config}
      />
    </div>
  );
}

export default function IntradayPage() {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-slate-50 dark:bg-[#0b0f17] p-8 text-slate-500 dark:text-slate-400 flex items-center justify-center">
          <div className="flex items-center gap-2">
            <ArrowPathIcon className="w-5 h-5 animate-spin text-blue-500" />
            <span>Loading Intraday Pro Cockpit...</span>
          </div>
        </div>
      }
    >
      <IntradayDashboard />
    </Suspense>
  );
}
