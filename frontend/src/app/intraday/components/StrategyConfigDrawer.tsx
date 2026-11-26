"use client";

import React, { useEffect } from "react";
import {
  XMarkIcon,
  AdjustmentsHorizontalIcon,
  ClockIcon,
  ShieldCheckIcon,
  FireIcon,
  ChartBarIcon,
} from "@heroicons/react/24/outline";

interface StrategyConfigDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  config: any;
}

export default function StrategyConfigDrawer({
  isOpen,
  onClose,
  config,
}: StrategyConfigDrawerProps) {
  // ESC key to close
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && isOpen) {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen || !config) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-end bg-slate-900/60 backdrop-blur-sm animate-in fade-in duration-200">
      <div
        className="bg-white dark:bg-slate-900 border-l border-slate-200 dark:border-slate-800 w-full max-w-xl h-full p-6 shadow-2xl flex flex-col justify-between overflow-y-auto space-y-6 text-slate-900 dark:text-slate-100"
        role="dialog"
        aria-modal="true"
      >
        <div className="space-y-6">
          {/* Header */}
          <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 pb-4">
            <div className="flex items-center gap-2.5">
              <div className="w-10 h-10 rounded-xl bg-amber-50 dark:bg-amber-950/50 border border-amber-200 dark:border-amber-800 flex items-center justify-center text-amber-600 dark:text-amber-400">
                <AdjustmentsHorizontalIcon className="w-6 h-6" />
              </div>
              <div>
                <h2 className="text-lg font-bold tracking-tight">
                  Intraday Strategy Specification
                </h2>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  {config.name || "1H ORB + CPR + VWAP Intraday"} (v{config.version || "2.1"})
                </div>
              </div>
            </div>
            <button
              onClick={onClose}
              className="p-2 rounded-xl text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
            >
              <XMarkIcon className="w-5 h-5" />
            </button>
          </div>

          {/* Description */}
          <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed bg-slate-50 dark:bg-slate-850 p-3.5 rounded-xl border border-slate-200/60 dark:border-slate-800">
            {config.description ||
              "Quantitative 1-hour Opening Range Breakout strategy enhanced with Daily Pivot CPR, Volume-Weighted Average Price (VWAP), 5-hour max holding duration, and mandatory 15:15 IST automated square-off."}
          </p>

          {/* Core Intraday Parameters Grid */}
          <div className="space-y-3">
            <div className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <ClockIcon className="w-4 h-4 text-blue-500" />
              Execution & Holding Timeframes
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="p-3 bg-slate-50 dark:bg-slate-800/40 rounded-xl border border-slate-200/60 dark:border-slate-800">
                <span className="text-slate-500 dark:text-slate-400">Opening Range Period</span>
                <div className="font-mono font-bold text-slate-900 dark:text-slate-100 mt-1">
                  09:15 - 10:15 IST (1 Hour)
                </div>
              </div>

              <div className="p-3 bg-slate-50 dark:bg-slate-800/40 rounded-xl border border-slate-200/60 dark:border-slate-800">
                <span className="text-slate-500 dark:text-slate-400">Execution Candle</span>
                <div className="font-mono font-bold text-slate-900 dark:text-slate-100 mt-1">
                  5-Minute Micro Execution
                </div>
              </div>

              <div className="p-3 bg-slate-50 dark:bg-slate-800/40 rounded-xl border border-slate-200/60 dark:border-slate-800">
                <span className="text-slate-500 dark:text-slate-400">Max Holding Duration</span>
                <div className="font-mono font-bold text-blue-600 dark:text-blue-400 mt-1">
                  5.0 Hours (300 mins max)
                </div>
              </div>

              <div className="p-3 bg-rose-50/50 dark:bg-rose-950/20 rounded-xl border border-rose-200 dark:border-rose-900/40">
                <span className="text-rose-600 dark:text-rose-400 font-semibold">
                  Mandatory Auto Square-Off
                </span>
                <div className="font-mono font-bold text-rose-600 dark:text-rose-400 mt-1">
                  15:15 IST Strict EOD
                </div>
              </div>
            </div>
          </div>

          {/* Profit Taking & Trailing Logic */}
          <div className="space-y-3">
            <div className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <FireIcon className="w-4 h-4 text-emerald-500" />
              Target Multipliers & Trailing Risk Rules
            </div>

            <div className="space-y-2 text-xs">
              <div className="p-3 bg-emerald-50/50 dark:bg-emerald-950/20 rounded-xl border border-emerald-200 dark:border-emerald-800/50 flex items-center justify-between">
                <div>
                  <div className="font-bold text-emerald-800 dark:text-emerald-300">
                    Target 1: 1.8x ATR (Lock 50%)
                  </div>
                  <div className="text-[11px] text-emerald-700 dark:text-emerald-400/90 mt-0.5">
                    Locks 50% profit immediately and automatically trails Stop Loss to entry price (breakeven).
                  </div>
                </div>
                <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400 text-sm">
                  1.8x ATR
                </span>
              </div>

              <div className="p-3 bg-emerald-50/50 dark:bg-emerald-950/20 rounded-xl border border-emerald-200 dark:border-emerald-800/50 flex items-center justify-between">
                <div>
                  <div className="font-bold text-emerald-800 dark:text-emerald-300">
                    Target 2: 3.0x ATR (Runner)
                  </div>
                  <div className="text-[11px] text-emerald-700 dark:text-emerald-400/90 mt-0.5">
                    Remaining 50% runners capture super-trend day expansions.
                  </div>
                </div>
                <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400 text-sm">
                  3.0x ATR
                </span>
              </div>

              <div className="p-3 bg-rose-50/50 dark:bg-rose-950/20 rounded-xl border border-rose-200 dark:border-rose-800/50 flex items-center justify-between">
                <div>
                  <div className="font-bold text-rose-800 dark:text-rose-300">
                    Stop Loss: 1.2x ATR
                  </div>
                  <div className="text-[11px] text-rose-700 dark:text-rose-400/90 mt-0.5">
                    Defined beyond 1H ORB Low or 1.2x ATR, whichever provides stricter risk buffer.
                  </div>
                </div>
                <span className="font-mono font-bold text-rose-600 dark:text-rose-400 text-sm">
                  1.2x ATR
                </span>
              </div>
            </div>
          </div>

          {/* Confluence Gates Checklist */}
          <div className="space-y-3">
            <div className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <ShieldCheckIcon className="w-4 h-4 text-indigo-500" />
              Quantitative Confluence Gates
            </div>

            <ul className="text-xs space-y-2 text-slate-600 dark:text-slate-300">
              <li className="flex items-start gap-2">
                <span className="text-emerald-500 font-bold">✓</span>
                <span>Breakout above 1-Hour Opening Range High with &gt;1.5x 20-period volume surge.</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-emerald-500 font-bold">✓</span>
                <span>Price trading strictly above Volume-Weighted Average Price (VWAP).</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-emerald-500 font-bold">✓</span>
                <span>Daily CPR regime verification (Narrow CPR indicates higher probability trend day).</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-emerald-500 font-bold">✓</span>
                <span>Max risk per trade limited to 1.0% of portfolio with 5x MIS leverage.</span>
              </li>
            </ul>
          </div>
        </div>

        {/* Footer */}
        <div className="pt-4 border-t border-slate-200 dark:border-slate-800 flex justify-end">
          <button
            onClick={onClose}
            className="px-5 py-2.5 bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 font-semibold rounded-xl text-xs shadow-sm hover:opacity-90 transition"
          >
            Close Specification
          </button>
        </div>
      </div>
    </div>
  );
}
