"use client";

import React, { useState, useEffect, useMemo } from "react";
import { IntradaySignal } from "@/lib/api";
import { cleanSymbol, formatDecimal } from "@/lib/utils";
import {
  XMarkIcon,
  BoltIcon,
  ClockIcon,
  ShieldCheckIcon,
  ShieldExclamationIcon,
  InformationCircleIcon,
} from "@heroicons/react/24/solid";

interface TradeExecutionModalProps {
  signal: IntradaySignal | null;
  isOpen: boolean;
  onClose: () => void;
  onConfirm: (signal: IntradaySignal, quantity: number) => Promise<void>;
}

export default function TradeExecutionModal({
  signal,
  isOpen,
  onClose,
  onConfirm,
}: TradeExecutionModalProps) {
  const [quantity, setQuantity] = useState<number>(50);
  const [submitting, setSubmitting] = useState<boolean>(false);

  useEffect(() => {
    if (signal) {
      // Choose smart default quantity based on stock price
      const price = signal.current_price || 1000;
      if (price > 3000) setQuantity(10);
      else if (price > 1000) setQuantity(30);
      else if (price > 300) setQuantity(75);
      else setQuantity(150);
    }
  }, [signal]);

  // Handle ESC key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && isOpen && !submitting) {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, submitting, onClose]);

  const stats = useMemo(() => {
    if (!signal) return null;
    const price = signal.current_price;
    const sl = signal.stop_loss;
    const t1 = signal.target_1;
    const t2 = signal.target_2;
    const qty = Math.max(1, quantity);

    const notional = price * qty;
    const margin5x = notional / 5; // 5x MIS margin requirement
    const risk = Math.max(0, (price - sl) * qty);
    const profitT1 = Math.max(0, (t1 - price) * (qty * 0.5));
    const profitT2 = Math.max(0, (t2 - price) * (qty * 0.5));
    const totalPotentialProfit = profitT1 + profitT2;
    const rr = risk > 0 ? (totalPotentialProfit / risk).toFixed(2) : "2.5";

    return {
      price,
      notional,
      margin5x,
      risk,
      profitT1,
      profitT2,
      totalPotentialProfit,
      rr,
    };
  }, [signal, quantity]);

  if (!isOpen || !signal || !stats) return null;

  const symbol = cleanSymbol(signal.symbol);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (quantity <= 0) return;
    try {
      setSubmitting(true);
      await onConfirm(signal, quantity);
      onClose();
    } catch {
      // Error handled by parent caller
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/70 backdrop-blur-sm animate-in fade-in duration-200">
      <div
        className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-3xl max-w-lg w-full p-6 shadow-2xl space-y-5 text-slate-900 dark:text-slate-100"
        role="dialog"
        aria-modal="true"
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 pb-4">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-blue-50 dark:bg-blue-950/50 border border-blue-200 dark:border-blue-800 flex items-center justify-center text-blue-600 dark:text-blue-400">
              <BoltIcon className="w-5 h-5 text-amber-500" />
            </div>
            <div>
              <h2 className="text-base font-bold tracking-tight">
                Execute Paper Intraday Trade
              </h2>
              <div className="text-xs text-slate-500 dark:text-slate-400">
                {symbol} • 1H ORB Breakout Execution
              </div>
            </div>
          </div>
          <button
            onClick={onClose}
            disabled={submitting}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
          >
            <XMarkIcon className="w-5 h-5" />
          </button>
        </div>

        {/* 5-Hour Holding Reminder Banner */}
        <div className="bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800/60 rounded-2xl p-3 flex items-start gap-2.5 text-xs text-amber-800 dark:text-amber-300">
          <ClockIcon className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <div className="font-bold">Quantitative Holding Window Rule</div>
            <div className="text-[11px] text-amber-700 dark:text-amber-400/90 mt-0.5 leading-relaxed">
              Intraday MIS Order: Maximum holding time is <strong>5.0 hours</strong>. Any open balance will automatically square-off at <strong>15:15 IST</strong>.
            </div>
          </div>
        </div>

        {/* Price & Target Context Grid */}
        <div className="grid grid-cols-3 gap-2 p-3 bg-slate-50 dark:bg-slate-800/40 rounded-2xl border border-slate-200/60 dark:border-slate-800 text-center text-xs">
          <div>
            <div className="text-[10px] uppercase font-bold text-slate-400">Entry Price</div>
            <div className="font-mono font-bold text-blue-600 dark:text-blue-400 text-sm mt-0.5">
              ₹{formatDecimal(stats.price, 2)}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase font-bold text-slate-400">Stop Loss</div>
            <div className="font-mono font-bold text-rose-600 dark:text-rose-400 text-sm mt-0.5">
              ₹{formatDecimal(signal.stop_loss, 2)}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase font-bold text-slate-400">Target 1 (50%)</div>
            <div className="font-mono font-bold text-emerald-600 dark:text-emerald-400 text-sm mt-0.5">
              ₹{formatDecimal(signal.target_1, 2)}
            </div>
          </div>
        </div>

        {/* Quantity Input Form */}
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <label htmlFor="quantity-input" className="font-semibold text-slate-700 dark:text-slate-300">
                Order Quantity (Shares)
              </label>
              <span className="text-[11px] text-slate-500 font-mono">
                Notional: ₹{formatDecimal(stats.notional, 0)}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <input
                id="quantity-input"
                type="number"
                min="1"
                step="1"
                value={quantity}
                onChange={(e) => setQuantity(Math.max(1, parseInt(e.target.value || "1", 10)))}
                className="w-full px-4 py-2.5 bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-xl font-mono text-sm font-bold focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>

            {/* Quick Quantity Presets */}
            <div className="flex items-center gap-1.5 mt-2">
              {[25, 50, 100, 200, 500].map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => setQuantity(preset)}
                  className={`px-2.5 py-1 text-xs rounded-lg font-mono font-medium border transition ${
                    quantity === preset
                      ? "bg-blue-600 text-white border-blue-600"
                      : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700 hover:bg-slate-200 dark:hover:bg-slate-700"
                  }`}
                >
                  {preset}
                </button>
              ))}
            </div>
          </div>

          {/* MIS Margin & Risk/Reward Breakdown */}
          <div className="border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 space-y-2.5 bg-slate-50/50 dark:bg-slate-850/40 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-500 dark:text-slate-400">Intraday MIS Margin (5x):</span>
              <span className="font-mono font-bold text-slate-900 dark:text-slate-100">
                ₹{formatDecimal(stats.margin5x, 2)}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-rose-600 dark:text-rose-400 font-medium">
                Max ₹ Risk at Stop Loss:
              </span>
              <span className="font-mono font-bold text-rose-600 dark:text-rose-400">
                -₹{formatDecimal(stats.risk, 2)}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-emerald-600 dark:text-emerald-400 font-medium">
                Target 1 Profit (50% book):
              </span>
              <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400">
                +₹{formatDecimal(stats.profitT1, 2)}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-emerald-600 dark:text-emerald-400 font-medium">
                Target 2 Profit (50% runner):
              </span>
              <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400">
                +₹{formatDecimal(stats.profitT2, 2)}
              </span>
            </div>
            <div className="flex items-center justify-between pt-1 border-t border-slate-200 dark:border-slate-800 font-bold">
              <span className="text-slate-700 dark:text-slate-300">Risk : Reward Ratio:</span>
              <span className="font-mono text-blue-600 dark:text-blue-400">
                1 : {stats.rr}
              </span>
            </div>
          </div>

          {/* Buttons */}
          <div className="flex items-center justify-end gap-2.5 pt-2">
            <button
              type="button"
              onClick={onClose}
              disabled={submitting}
              className="px-4 py-2.5 rounded-xl border border-slate-200 dark:border-slate-700 text-xs font-semibold text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 active:bg-blue-800 text-white font-semibold text-xs shadow-md shadow-blue-500/20 transition flex items-center gap-1.5 disabled:opacity-50"
            >
              <BoltIcon className="w-4 h-4 text-amber-300" />
              <span>{submitting ? "Executing Order..." : "Confirm Paper Execution"}</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
