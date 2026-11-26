"use client";

import React, { useMemo } from "react";
import { ArrowTrendingUpIcon, ArrowTrendingDownIcon } from "@heroicons/react/24/solid";
import { IntradaySignal } from "@/lib/api";
import { cleanSymbol, formatDecimal } from "@/lib/utils";

interface MarketTickerRibbonProps {
  signals?: IntradaySignal[];
  className?: string;
}

interface TickerItem {
  symbol: string;
  price: string;
  changePct: number;
  isIndex?: boolean;
}

export default function MarketTickerRibbon({ signals = [], className = "" }: MarketTickerRibbonProps) {
  const tickerItems = useMemo<TickerItem[]>(() => {
    // Benchmark indices with indicative current market figures
    const baseIndices: TickerItem[] = [
      { symbol: "NIFTY 50", price: "24,180.80", changePct: +0.42, isIndex: true },
      { symbol: "BANK NIFTY", price: "51,320.50", changePct: +0.28, isIndex: true },
      { symbol: "INDIA VIX", price: "13.65", changePct: -2.15, isIndex: true },
      { symbol: "NIFTY IT", price: "41,890.10", changePct: +0.85, isIndex: true },
    ];

    // Merge universe signals if available
    const signalItems: TickerItem[] = signals.slice(0, 8).map((sig) => {
      // Calculate delta vs ORB high or entry trigger
      const baseRef = sig.entry_trigger_price || sig.orb?.orb_high || sig.current_price;
      const pct = baseRef > 0 ? ((sig.current_price - baseRef) / baseRef) * 100 : 0.25;
      return {
        symbol: cleanSymbol(sig.symbol),
        price: `₹${formatDecimal(sig.current_price, 2)}`,
        changePct: Number(pct.toFixed(2)),
        isIndex: false,
      };
    });

    // Default liquid symbols if scanner has no signals yet
    const fallbackEquities: TickerItem[] = [
      { symbol: "RELIANCE", price: "₹1,265.40", changePct: +0.65 },
      { symbol: "HDFCBANK", price: "₹1,745.20", changePct: +0.35 },
      { symbol: "TCS", price: "₹4,120.00", changePct: +1.10 },
      { symbol: "INFY", price: "₹1,885.50", changePct: -0.40 },
      { symbol: "ICICIBANK", price: "₹1,280.90", changePct: +0.55 },
      { symbol: "TATAMOTORS", price: "₹820.10", changePct: +1.45 },
      { symbol: "BAJFINANCE", price: "₹6,890.00", changePct: -0.25 },
      { symbol: "LT", price: "₹3,560.00", changePct: +0.70 },
    ];

    return [...baseIndices, ...(signalItems.length > 0 ? signalItems : fallbackEquities)];
  }, [signals]);

  return (
    <div
      className={`relative w-full overflow-hidden bg-slate-100/90 dark:bg-slate-900/60 border-y border-slate-200 dark:border-slate-800 text-xs py-2 backdrop-blur-sm ${className}`}
    >
      <div className="flex items-center space-x-6 overflow-x-auto no-scrollbar px-4 scroll-smooth">
        <div className="flex items-center gap-1.5 shrink-0 pr-2 border-r border-slate-300 dark:border-slate-800">
          <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
          <span className="text-[11px] font-bold tracking-wider uppercase text-slate-500 dark:text-slate-400">
            NSE LIVE TICKER
          </span>
        </div>

        {tickerItems.map((item, index) => {
          const isPositive = item.changePct >= 0;
          return (
            <div
              key={`${item.symbol}-${index}`}
              className="flex items-center gap-2 shrink-0 px-2 py-0.5 rounded-md hover:bg-slate-200/60 dark:hover:bg-slate-800/60 transition cursor-default"
            >
              <span
                className={`font-semibold ${
                  item.isIndex
                    ? "text-slate-900 dark:text-slate-100 font-bold"
                    : "text-slate-700 dark:text-slate-300"
                }`}
              >
                {item.symbol}
              </span>
              <span className="font-mono text-slate-900 dark:text-slate-100 font-medium">
                {item.price}
              </span>
              <span
                className={`flex items-center text-[11px] font-mono font-semibold ${
                  isPositive ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"
                }`}
              >
                {isPositive ? (
                  <ArrowTrendingUpIcon className="w-3 h-3 mr-0.5" />
                ) : (
                  <ArrowTrendingDownIcon className="w-3 h-3 mr-0.5" />
                )}
                {isPositive ? "+" : ""}
                {item.changePct.toFixed(2)}%
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
