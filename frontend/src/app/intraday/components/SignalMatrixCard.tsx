"use client";

import React from "react";
import { IntradaySignal } from "@/lib/api";
import { cleanSymbol, formatDecimal } from "@/lib/utils";
import StockPickNoteTag from "../../../app/components/StockPickNoteTag";
import {
  FireIcon,
  BoltIcon,
  ClockIcon,
  ArrowTrendingUpIcon,
  ShieldExclamationIcon,
  CheckBadgeIcon,
} from "@heroicons/react/24/solid";

interface SignalMatrixCardProps {
  signal: IntradaySignal;
  onExecute: (sig: IntradaySignal) => void;
}

export default function SignalMatrixCard({ signal, onExecute }: SignalMatrixCardProps) {
  const symbol = cleanSymbol(signal.symbol);
  const currentPrice = signal.current_price;
  const entryTrigger = signal.entry_trigger_price || signal.orb?.orb_high || currentPrice;
  const deltaPct = entryTrigger > 0 ? ((currentPrice - entryTrigger) / entryTrigger) * 100 : 0;
  const isAboveTrigger = deltaPct >= 0;

  const stopLoss = signal.stop_loss;
  const target1 = signal.target_1;
  const target2 = signal.target_2;

  const slPct = entryTrigger > 0 ? ((stopLoss - entryTrigger) / entryTrigger) * 100 : -1.2;
  const t1Pct = entryTrigger > 0 ? ((target1 - entryTrigger) / entryTrigger) * 100 : 1.8;
  const t2Pct = entryTrigger > 0 ? ((target2 - entryTrigger) / entryTrigger) * 100 : 3.0;

  const score = Math.round(
    (signal.confluence_score ?? 0.85) * (signal.confluence_score <= 1 ? 100 : 1)
  );

  const vwapDist =
    signal.current_vwap > 0
      ? ((currentPrice - signal.current_vwap) / signal.current_vwap) * 100
      : 0;

  const isNarrowCPR = signal.cpr?.is_narrow;
  const volSurge = signal.volume_ratio || 1.8;
  const rrRatio = signal.rr_ratio || (Math.abs(t1Pct / (slPct || 1))).toFixed(1);

  // Position bar calculation
  const minVal = Math.min(stopLoss, currentPrice, entryTrigger);
  const maxVal = Math.max(target2, currentPrice, entryTrigger);
  const span = maxVal - minVal || 1;

  const triggerLeftPct = Math.min(100, Math.max(0, ((entryTrigger - minVal) / span) * 100));
  const t1LeftPct = Math.min(100, Math.max(0, ((target1 - minVal) / span) * 100));
  const currentLeftPct = Math.min(100, Math.max(0, ((currentPrice - minVal) / span) * 100));

  return (
    <div className="bg-white dark:bg-slate-900/90 border border-slate-200 dark:border-slate-800 hover:border-blue-400 dark:hover:border-blue-600 rounded-2xl p-5 shadow-sm hover:shadow-md transition-all flex flex-col justify-between space-y-4">
      {/* Top Header: Symbol, Confluence Pill & Action Button */}
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="text-lg font-bold text-slate-900 dark:text-slate-100 tracking-tight">
              {symbol}
            </h3>
            <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-blue-100 dark:bg-blue-950/60 text-blue-700 dark:text-blue-400 border border-blue-200 dark:border-blue-800">
              1H ORB BREAKOUT
            </span>
            {signal.all_gates_passed && (
              <span className="flex items-center text-[10px] font-bold text-emerald-600 dark:text-emerald-400">
                <CheckBadgeIcon className="w-3.5 h-3.5 mr-0.5" />
                ALL GATES PASSED
              </span>
            )}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Macro Bullish • 1H Range: ₹{formatDecimal(signal.orb?.orb_low, 2)} - ₹
            {formatDecimal(signal.orb?.orb_high, 2)}
          </div>
        </div>

        {/* Confluence Score Pill */}
        <div className="flex flex-col items-end">
          <div
            className={`px-3 py-1 rounded-xl font-bold font-mono text-xs border flex items-center gap-1 shadow-sm ${
              score >= 90
                ? "bg-emerald-50 dark:bg-emerald-950/50 text-emerald-700 dark:text-emerald-300 border-emerald-300 dark:border-emerald-700"
                : "bg-amber-50 dark:bg-amber-950/50 text-amber-700 dark:text-amber-300 border-amber-300 dark:border-amber-700"
            }`}
          >
            <FireIcon className="w-3.5 h-3.5" />
            <span>{score}/100</span>
          </div>
          <span className="text-[10px] text-slate-500 dark:text-slate-400 mt-0.5 font-medium">
            Confluence
          </span>
        </div>
      </div>

      {/* Quantitative Holding Banner */}
      <div className="bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/60 rounded-xl px-3 py-2 flex items-center justify-between text-xs text-slate-700 dark:text-slate-200">
        <div className="flex items-center gap-1.5 font-medium">
          <ClockIcon className="w-4 h-4 text-blue-500 shrink-0" />
          <span>⏱ Max Hold: 5.0 Hours</span>
          <span className="text-slate-400">•</span>
          <span className="text-slate-500 dark:text-slate-400">Mandatory Auto Square-Off at 15:15 IST</span>
        </div>
        <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-indigo-100 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300">
          1 : {rrRatio} R:R
        </span>
      </div>

      {/* Price Trigger & Live Price Metrics */}
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 bg-slate-50/70 dark:bg-slate-800/40 p-3 rounded-xl border border-slate-200/60 dark:border-slate-800/60">
        <div>
          <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-slate-400">
            1st-Hour Entry Trigger
          </div>
          <div className="text-base font-bold font-mono text-blue-600 dark:text-blue-400 mt-0.5">
            ₹{formatDecimal(entryTrigger, 2)}
          </div>
          <div className="text-[10px] font-mono text-slate-500">
            ORB High + Buffer
          </div>
        </div>

        <div>
          <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-slate-400">
            Current Price
          </div>
          <div className="text-base font-bold font-mono text-slate-900 dark:text-slate-100 mt-0.5">
            ₹{formatDecimal(currentPrice, 2)}
          </div>
          <div
            className={`text-[10px] font-mono font-semibold flex items-center ${
              isAboveTrigger ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600 dark:text-amber-400"
            }`}
          >
            {isAboveTrigger ? "+" : ""}
            {deltaPct.toFixed(2)}% {isAboveTrigger ? "above trigger" : "below trigger"}
          </div>
        </div>

        <div className="col-span-2 sm:col-span-1">
          <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-slate-400">
            Stop Loss (1.2x ATR)
          </div>
          <div className="text-base font-bold font-mono text-rose-600 dark:text-rose-400 mt-0.5">
            ₹{formatDecimal(stopLoss, 2)}
          </div>
          <div className="text-[10px] font-mono text-rose-500">
            {slPct.toFixed(2)}% Max Risk
          </div>
        </div>
      </div>

      {/* Visual Price Progress Bar (Stop Loss < Entry Trigger < Target 1 < Target 2) */}
      <div className="space-y-1.5 pt-1">
        <div className="flex items-center justify-between text-[11px] font-mono text-slate-600 dark:text-slate-400">
          <span className="text-rose-600 dark:text-rose-400 font-semibold">
            SL: ₹{formatDecimal(stopLoss, 1)}
          </span>
          <span className="text-blue-600 dark:text-blue-400 font-semibold">
            Entry: ₹{formatDecimal(entryTrigger, 1)}
          </span>
          <span className="text-emerald-600 dark:text-emerald-400 font-semibold">
            T1 (50%): ₹{formatDecimal(target1, 1)}
          </span>
          <span className="text-emerald-500 dark:text-emerald-300 font-semibold">
            T2: ₹{formatDecimal(target2, 1)}
          </span>
        </div>

        {/* Progress Gauge */}
        <div className="relative w-full h-3 bg-slate-200 dark:bg-slate-800 rounded-full overflow-visible">
          {/* Risk Zone (SL to Entry) */}
          <div
            className="absolute top-0 bottom-0 left-0 bg-rose-500/30 rounded-l-full"
            style={{ width: `${triggerLeftPct}%` }}
          />
          {/* Target Zone (Entry to T2) */}
          <div
            className="absolute top-0 bottom-0 bg-emerald-500/30 rounded-r-full"
            style={{ left: `${triggerLeftPct}%`, width: `${100 - triggerLeftPct}%` }}
          />

          {/* Target 1 Marker Line */}
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-emerald-600 dark:bg-emerald-400 z-10"
            style={{ left: `${t1LeftPct}%` }}
            title={`Target 1: ₹${target1}`}
          />

          {/* Current Price Pin */}
          <div
            className="absolute top-1/2 -translate-y-1/2 w-4 h-4 rounded-full bg-blue-600 dark:bg-blue-400 border-2 border-white dark:border-slate-900 shadow-md z-20 transition-all duration-500"
            style={{ left: `calc(${currentLeftPct}% - 8px)` }}
            title={`Current Price: ₹${currentPrice}`}
          />
        </div>

        <div className="flex justify-between text-[10px] text-slate-400 font-mono">
          <span>{slPct.toFixed(1)}%</span>
          <span>0.0% Trigger</span>
          <span>+{t1Pct.toFixed(1)}% Lock 50%</span>
          <span>+{t2Pct.toFixed(1)}% Runner</span>
        </div>
      </div>

      {/* Technical Confluence Badges */}
      <div className="flex flex-wrap items-center gap-1.5 pt-1">
        <span
          className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
            vwapDist >= 0
              ? "bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-400 border-emerald-200 dark:border-emerald-800"
              : "bg-slate-100 dark:bg-slate-800 text-slate-500 border-slate-300 dark:border-slate-700"
          }`}
        >
          VWAP: {vwapDist >= 0 ? "+" : ""}{vwapDist.toFixed(2)}%
        </span>

        <span
          className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
            isNarrowCPR
              ? "bg-indigo-50 dark:bg-indigo-950/40 text-indigo-700 dark:text-indigo-400 border-indigo-200 dark:border-indigo-800"
              : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400 border-slate-300 dark:border-slate-700"
          }`}
        >
          {isNarrowCPR ? "🔥 Narrow CPR (Trend Day)" : "Standard CPR"}
        </span>

        <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-amber-50 dark:bg-amber-950/40 text-amber-700 dark:text-amber-400 border border-amber-200 dark:border-amber-800">
          ⚡ {volSurge.toFixed(1)}x Vol Surge
        </span>
      </div>

      {/* Note / Context */}
      <div className="pt-1">
        <StockPickNoteTag
          symbol={symbol}
          note={
            signal.reason ||
            `1H ORB breakout trigger at ₹${entryTrigger} with VWAP support and CPR confluence.`
          }
        />
      </div>

      {/* Action Button */}
      <div className="pt-2">
        <button
          onClick={() => onExecute(signal)}
          className="w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-blue-600 hover:bg-blue-700 active:bg-blue-800 text-white font-semibold rounded-xl text-xs shadow-sm hover:shadow transition"
        >
          <BoltIcon className="w-4 h-4 text-amber-300" />
          <span>Execute Paper Trade</span>
        </button>
      </div>
    </div>
  );
}
