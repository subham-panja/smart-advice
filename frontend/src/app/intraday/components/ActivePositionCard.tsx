"use client";

import React, { useMemo } from "react";
import { IntradayPosition } from "@/lib/api";
import { cleanSymbol, formatDecimal } from "@/lib/utils";
import StockPickNoteTag from "../../../app/components/StockPickNoteTag";
import {
  ClockIcon,
  ShieldCheckIcon,
  ArrowTrendingUpIcon,
  ArrowTrendingDownIcon,
  CheckBadgeIcon,
  XCircleIcon,
} from "@heroicons/react/24/solid";

interface ActivePositionCardProps {
  position: IntradayPosition;
  onSquareOff: (positionId: string) => void;
  closing?: boolean;
}

export default function ActivePositionCard({
  position,
  onSquareOff,
  closing = false,
}: ActivePositionCardProps) {
  const symbol = cleanSymbol(position.symbol);
  const entryPrice = position.entry_price;
  const currentPrice = position.current_price ?? entryPrice;
  const stopLoss = position.stop_loss;
  const target1 = position.target_1;
  const target2 = position.target_2;
  const qty = position.quantity;

  const unrealizedPnl = position.unrealized_pnl ?? (currentPrice - entryPrice) * qty;
  const realizedPnl = position.realized_pnl ?? 0;
  const isProfit = unrealizedPnl >= 0;
  const pnlPct = entryPrice > 0 ? ((currentPrice - entryPrice) / entryPrice) * 100 : 0;

  // T1 hit detection
  const isT1Hit = position.t1_hit || currentPrice >= target1;
  const effectiveStopLoss = isT1Hit || position.sl_trailed_to_breakeven ? entryPrice : stopLoss;

  // Holding time calculation
  const holdingElapsed = position.holding_time_elapsed || "0m";
  const timeTo1515 = position.time_remaining_until_1515 || "In session";

  // Visual Price Position
  const minVal = Math.min(stopLoss, entryPrice, currentPrice);
  const maxVal = Math.max(target2, currentPrice, entryPrice);
  const span = maxVal - minVal || 1;

  const currentLeftPct = Math.min(100, Math.max(0, ((currentPrice - minVal) / span) * 100));
  const entryLeftPct = Math.min(100, Math.max(0, ((entryPrice - minVal) / span) * 100));
  const t1LeftPct = Math.min(100, Math.max(0, ((target1 - minVal) / span) * 100));

  return (
    <div className="bg-white dark:bg-slate-900/90 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm hover:shadow-md transition-all space-y-4">
      {/* Header: Symbol & Status */}
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="text-lg font-bold text-slate-900 dark:text-slate-100 tracking-tight">
              {symbol}
            </h3>
            <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-100 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-400 border border-emerald-300 dark:border-emerald-800">
              LONG • {qty} QTY
            </span>
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Entry: ₹{formatDecimal(entryPrice, 2)} • Investment: ₹
            {formatDecimal(entryPrice * qty, 2)}
          </div>
        </div>

        {/* Unrealized P&L Pill */}
        <div className="flex flex-col items-end">
          <div
            className={`px-3 py-1.5 rounded-xl font-bold font-mono text-sm border flex items-center gap-1 shadow-sm ${
              isProfit
                ? "bg-emerald-50 dark:bg-emerald-950/50 text-emerald-700 dark:text-emerald-300 border-emerald-300 dark:border-emerald-700"
                : "bg-rose-50 dark:bg-rose-950/50 text-rose-700 dark:text-rose-300 border-rose-300 dark:border-rose-700"
            }`}
          >
            {isProfit ? (
              <ArrowTrendingUpIcon className="w-4 h-4 text-emerald-600 dark:text-emerald-400" />
            ) : (
              <ArrowTrendingDownIcon className="w-4 h-4 text-rose-600 dark:text-rose-400" />
            )}
            <span>
              {isProfit ? "+" : ""}₹{formatDecimal(unrealizedPnl, 2)}
            </span>
          </div>
          <span
            className={`text-[11px] font-mono font-semibold mt-0.5 ${
              isProfit ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"
            }`}
          >
            {isProfit ? "+" : ""}
            {pnlPct.toFixed(2)}%
          </span>
        </div>
      </div>

      {/* Target 1 Hit Banner if triggered */}
      {isT1Hit && (
        <div className="bg-emerald-50 dark:bg-emerald-950/60 border border-emerald-300 dark:border-emerald-700 rounded-xl px-3.5 py-2 flex items-center gap-2 text-xs text-emerald-800 dark:text-emerald-300 shadow-sm animate-pulse">
          <CheckBadgeIcon className="w-4 h-4 text-emerald-600 shrink-0" />
          <span className="font-bold tracking-tight">
            TARGET 1 HIT • 50% LOCKED • SL TRAILED TO BREAKEVEN (₹{formatDecimal(entryPrice, 2)})
          </span>
        </div>
      )}

      {/* Dynamic Holding Time Tracker */}
      <div className="bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/60 rounded-xl p-3 grid grid-cols-2 gap-2 text-xs">
        <div>
          <div className="text-[10px] font-bold uppercase text-slate-500 dark:text-slate-400 flex items-center gap-1">
            <ClockIcon className="w-3.5 h-3.5 text-blue-500" />
            Holding Time Elapsed
          </div>
          <div className="text-xs font-semibold text-slate-800 dark:text-slate-200 mt-1 font-mono">
            {holdingElapsed} <span className="text-slate-400 font-normal">/ 5h Max</span>
          </div>
        </div>

        <div>
          <div className="text-[10px] font-bold uppercase text-slate-500 dark:text-slate-400 flex items-center gap-1">
            <ShieldCheckIcon className="w-3.5 h-3.5 text-amber-500" />
            Time to 15:15 IST
          </div>
          <div className="text-xs font-semibold text-amber-600 dark:text-amber-400 mt-1 font-mono">
            {timeTo1515}
          </div>
        </div>
      </div>

      {/* Price Progress Bar */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[11px] font-mono text-slate-600 dark:text-slate-400">
          <span className="text-rose-600 dark:text-rose-400 font-semibold">
            SL: ₹{formatDecimal(effectiveStopLoss, 1)}
          </span>
          <span className="text-blue-600 dark:text-blue-400 font-semibold">
            Entry: ₹{formatDecimal(entryPrice, 1)}
          </span>
          <span className="text-emerald-600 dark:text-emerald-400 font-semibold">
            T1: ₹{formatDecimal(target1, 1)}
          </span>
          <span className="text-emerald-500 dark:text-emerald-300 font-semibold">
            T2: ₹{formatDecimal(target2, 1)}
          </span>
        </div>

        {/* Gauge bar */}
        <div className="relative w-full h-2.5 bg-slate-200 dark:bg-slate-800 rounded-full overflow-visible">
          <div
            className="absolute top-0 bottom-0 left-0 bg-blue-500/20 rounded-l-full"
            style={{ width: `${entryLeftPct}%` }}
          />
          <div
            className="absolute top-0 bottom-0 bg-emerald-500/20 rounded-r-full"
            style={{ left: `${entryLeftPct}%`, width: `${100 - entryLeftPct}%` }}
          />
          {/* Target 1 mark */}
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-emerald-500 z-10"
            style={{ left: `${t1LeftPct}%` }}
          />
          {/* Current Pin */}
          <div
            className="absolute top-1/2 -translate-y-1/2 w-3.5 h-3.5 rounded-full bg-blue-600 dark:bg-blue-400 border-2 border-white dark:border-slate-900 shadow z-20 transition-all duration-300"
            style={{ left: `calc(${currentLeftPct}% - 7px)` }}
          />
        </div>
      </div>

      {/* Financials & Context */}
      <div className="flex items-center justify-between pt-1 border-t border-slate-100 dark:border-slate-800 text-xs">
        <div>
          <span className="text-slate-500 dark:text-slate-400">Current Price: </span>
          <span className="font-mono font-bold text-slate-900 dark:text-slate-100">
            ₹{formatDecimal(currentPrice, 2)}
          </span>
        </div>

        {realizedPnl !== 0 && (
          <div>
            <span className="text-slate-500 dark:text-slate-400">Booked: </span>
            <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400">
              +₹{formatDecimal(realizedPnl, 2)}
            </span>
          </div>
        )}

        <button
          onClick={() => onSquareOff(position._id)}
          disabled={closing}
          className="px-3 py-1.5 bg-rose-50 hover:bg-rose-100 dark:bg-rose-950/40 dark:hover:bg-rose-900/60 text-rose-700 dark:text-rose-300 font-semibold rounded-lg text-xs border border-rose-200 dark:border-rose-800 transition disabled:opacity-50"
        >
          {closing ? "Closing..." : "Square Off"}
        </button>
      </div>

      <StockPickNoteTag
        symbol={symbol}
        note={
          position.note ||
          position.reason ||
          `Intraday 1H ORB breakout position. Target 1: ₹${target1}, Target 2: ₹${target2}, SL: ₹${effectiveStopLoss}.`
        }
      />
    </div>
  );
}
