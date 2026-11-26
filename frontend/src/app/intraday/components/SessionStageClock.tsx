"use client";

import React, { useState, useEffect } from "react";
import { ClockIcon, ShieldExclamationIcon, BoltIcon, CheckCircleIcon } from "@heroicons/react/24/outline";

interface SessionStageClockProps {
  className?: string;
}

interface StageInfo {
  id: number;
  name: string;
  shortName: string;
  timeRange: string;
  desc: string;
  startSec: number;
  endSec: number;
}

const STAGES: StageInfo[] = [
  {
    id: 1,
    name: "Pre-Market",
    shortName: "Pre-Market",
    timeRange: "09:00 - 09:15",
    desc: "Order Book & Global Cues",
    startSec: 9 * 3600,
    endSec: 9 * 3600 + 15 * 60,
  },
  {
    id: 2,
    name: "1H ORB Formation",
    shortName: "1H ORB",
    timeRange: "09:15 - 10:15",
    desc: "High/Low Boundary Locked",
    startSec: 9 * 3600 + 15 * 60,
    endSec: 10 * 3600 + 15 * 60,
  },
  {
    id: 3,
    name: "Prime Entry Window",
    shortName: "Prime Entry",
    timeRange: "10:15 - 14:15",
    desc: "1H Breakout + VWAP Execution",
    startSec: 10 * 3600 + 15 * 60,
    endSec: 14 * 3600 + 15 * 60,
  },
  {
    id: 4,
    name: "Power Hour",
    shortName: "Power Hour",
    timeRange: "14:15 - 15:15",
    desc: "Profit Lock & Trail to BE",
    startSec: 14 * 3600 + 15 * 60,
    endSec: 15 * 3600 + 15 * 60,
  },
  {
    id: 5,
    name: "15:15 Square-off",
    shortName: "Square-Off",
    timeRange: "15:15 - 15:30",
    desc: "Mandatory Position Close",
    startSec: 15 * 3600 + 15 * 60,
    endSec: 15 * 3600 + 30 * 60,
  },
];

export default function SessionStageClock({ className = "" }: SessionStageClockProps) {
  const [istTime, setIstTime] = useState<string>("");
  const [currentStageId, setCurrentStageId] = useState<number>(0);
  const [countdownText, setCountdownText] = useState<string>("--:--:--");
  const [isUrgent, setIsUrgent] = useState<boolean>(false);
  const [stageProgressPct, setStageProgressPct] = useState<number>(0);

  useEffect(() => {
    const updateClock = () => {
      const now = new Date();

      // Format live IST time
      const timeFormatter = new Intl.DateTimeFormat("en-IN", {
        timeZone: "Asia/Kolkata",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      });
      setIstTime(timeFormatter.format(now) + " IST");

      // Extract parts to calculate seconds from midnight IST
      const parts = new Intl.DateTimeFormat("en-IN", {
        timeZone: "Asia/Kolkata",
        hour: "numeric",
        minute: "numeric",
        second: "numeric",
        hour12: false,
      }).formatToParts(now);

      const h = parseInt(parts.find((p) => p.type === "hour")?.value || "0", 10);
      const m = parseInt(parts.find((p) => p.type === "minute")?.value || "0", 10);
      const s = parseInt(parts.find((p) => p.type === "second")?.value || "0", 10);
      const totalSec = h * 3600 + m * 60 + s;

      // Determine active stage
      let activeStage = 0;
      if (totalSec < STAGES[0].startSec) {
        activeStage = 0; // Early morning
      } else if (totalSec >= STAGES[4].startSec) {
        activeStage = 5; // Square off / closed
      } else {
        for (const st of STAGES) {
          if (totalSec >= st.startSec && totalSec < st.endSec) {
            activeStage = st.id;
            const progress = ((totalSec - st.startSec) / (st.endSec - st.startSec)) * 100;
            setStageProgressPct(Math.min(100, Math.max(0, Math.round(progress))));
            break;
          }
        }
      }
      setCurrentStageId(activeStage);

      // Countdown to 15:15 IST (Auto Square-Off)
      const squareOffSec = 15 * 3600 + 15 * 60; // 54900 seconds
      if (totalSec < STAGES[1].startSec) {
        // Before 09:15
        const diff = STAGES[1].startSec - totalSec;
        const diffH = Math.floor(diff / 3600);
        const diffM = Math.floor((diff % 3600) / 60);
        const diffS = diff % 60;
        setCountdownText(`Opens in ${diffH > 0 ? `${diffH}h ` : ""}${diffM}m ${diffS}s`);
        setIsUrgent(false);
      } else if (totalSec < squareOffSec) {
        const remaining = squareOffSec - totalSec;
        const remH = Math.floor(remaining / 3600);
        const remM = Math.floor((remaining % 3600) / 60);
        const remS = remaining % 60;
        setCountdownText(
          `${remH > 0 ? `${remH}h ` : ""}${remM.toString().padStart(2, "0")}m ${remS
            .toString()
            .padStart(2, "0")}s`
        );
        setIsUrgent(remaining <= 1800); // Pulse if < 30m
      } else {
        setCountdownText("Squared Off (Session Done)");
        setIsUrgent(false);
      }
    };

    updateClock();
    const interval = setInterval(updateClock, 1000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div
      className={`bg-white dark:bg-slate-900/90 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-4 backdrop-blur-sm ${className}`}
    >
      {/* Top Row: Clock & Countdown */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-blue-50 dark:bg-blue-950/50 border border-blue-200 dark:border-blue-800 flex items-center justify-center text-blue-600 dark:text-blue-400 shadow-sm">
            <ClockIcon className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              National Stock Exchange • IST Clock
            </div>
            <div className="text-xl font-bold font-mono tracking-tight text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <span>{istTime || "--:--:-- IST"}</span>
              <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-100 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-400 border border-emerald-300 dark:border-emerald-800">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 mr-1 animate-ping" />
                LIVE
              </span>
            </div>
          </div>
        </div>

        {/* Live Countdown Badge */}
        <div className="flex items-center gap-2.5">
          <div
            className={`px-4 py-2 rounded-xl border flex items-center gap-2.5 transition-all ${
              isUrgent
                ? "bg-rose-50 dark:bg-rose-950/50 border-rose-300 dark:border-rose-700 text-rose-700 dark:text-rose-300 animate-pulse shadow-rose-500/20 shadow-md"
                : "bg-slate-50 dark:bg-slate-800/60 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200"
            }`}
          >
            {isUrgent ? (
              <ShieldExclamationIcon className="w-5 h-5 text-rose-500 shrink-0" />
            ) : (
              <BoltIcon className="w-5 h-5 text-amber-500 shrink-0" />
            )}
            <div>
              <div className="text-[10px] uppercase font-bold tracking-wider text-slate-500 dark:text-slate-400">
                Auto Square-Off (15:15 IST)
              </div>
              <div className="font-mono font-bold text-sm tracking-tight">
                {countdownText}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 5-Stage Visual Progress Timeline */}
      <div className="space-y-2 pt-1">
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          {STAGES.map((stage) => {
            const isCompleted = currentStageId > stage.id;
            const isActive = currentStageId === stage.id;
            const isFuture = currentStageId < stage.id;

            return (
              <div
                key={stage.id}
                className={`relative rounded-xl p-3 border transition-all ${
                  isActive
                    ? "bg-blue-50 dark:bg-blue-950/40 border-blue-500 dark:border-blue-500 shadow-sm ring-1 ring-blue-500/30"
                    : isCompleted
                    ? "bg-slate-50 dark:bg-slate-800/40 border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400"
                    : "bg-slate-50/50 dark:bg-slate-900/40 border-slate-200/60 dark:border-slate-800/60 opacity-60"
                }`}
              >
                {/* Header with Stage # and time */}
                <div className="flex items-center justify-between mb-1.5">
                  <span
                    className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${
                      isActive
                        ? "bg-blue-600 text-white"
                        : isCompleted
                        ? "bg-emerald-100 dark:bg-emerald-950 text-emerald-700 dark:text-emerald-400"
                        : "bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-400"
                    }`}
                  >
                    {isCompleted ? "✓ DONE" : isActive ? "STAGE " + stage.id : "STAGE " + stage.id}
                  </span>
                  <span className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                    {stage.timeRange}
                  </span>
                </div>

                <div
                  className={`text-xs font-bold leading-tight ${
                    isActive
                      ? "text-blue-700 dark:text-blue-300"
                      : isCompleted
                      ? "text-slate-800 dark:text-slate-200"
                      : "text-slate-600 dark:text-slate-400"
                  }`}
                >
                  {stage.name}
                </div>

                <div className="text-[10px] text-slate-500 dark:text-slate-400 truncate mt-0.5">
                  {stage.desc}
                </div>

                {/* Micro Progress Bar inside active card */}
                {isActive && (
                  <div className="mt-2 w-full bg-blue-200 dark:bg-blue-900/60 rounded-full h-1 overflow-hidden">
                    <div
                      className="bg-blue-600 dark:bg-blue-400 h-1 rounded-full transition-all duration-1000"
                      style={{ width: `${stageProgressPct}%` }}
                    />
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
