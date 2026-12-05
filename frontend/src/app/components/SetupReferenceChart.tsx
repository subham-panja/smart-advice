'use client';

import React from 'react';

interface SetupReferenceChartProps {
  patternName: string;
  patternDetected?: string;
  reason?: string;
}

type SetupKind =
  | 'ema'
  | 'vcp'
  | '20d'
  | 'higher_low'
  | 'squeeze'
  | 'macd'
  | 'cup'
  | 'generic';

function resolveSetupKind(patternName: string, patternDetected?: string, reason?: string): SetupKind {
  const s = `${patternDetected || ''} ${patternName} ${reason || ''}`.toLowerCase();
  if (s.includes('pullback') || s.includes('ema')) return 'ema';
  if (s.includes('vcp') || s.includes('contraction')) return 'vcp';
  if (s.includes('bollinger') || s.includes('nr7') || s.includes('squeeze')) return 'squeeze';
  if (s.includes('macd') || s.includes('momentum')) return 'macd';
  if (s.includes('cup') || s.includes('rounding') || s.includes('double')) return 'cup';
  if (s.includes('20d') || s.includes('twenty_day') || s.includes('breakout')) return '20d';
  if (s.includes('higher_low') || s.includes('higher low')) return 'higher_low';
  return 'generic';
}

const SETUP_NOTES: Record<SetupKind, string> = {
  ema: 'Uptrend pulls back gently to rising 21 EMA support, then bounces with volume.',
  vcp: 'Tightening volatility contractions (T1 > T2 > T3) with volume dry-up into pivot breakout.',
  '20d': 'Price consolidates below 20-day high resistance before breaking out on expansion.',
  higher_low: 'Each pullback holds above the prior swing low (HL1 < HL2 < HL3), confirming buyer control.',
  squeeze: 'Bollinger bands pinch tightly together before an explosive upward breakout.',
  macd: 'Constructive price base followed by bullish MACD crossover above the zero line.',
  cup: 'Rounded U-shaped cup and tight handle consolidating below neckline before breakout.',
  generic: 'Constructive base followed by a clean pivot breakout with defined risk.',
};

function renderSetupSvg(kind: SetupKind) {
  switch (kind) {
    case 'ema':
      return (
        <g>
          <path
            d="M 16 108 Q 110 92, 200 72 T 344 34"
            fill="none"
            stroke="#f59e0b"
            strokeWidth="2"
            strokeDasharray="4 3"
          />
          <text x="296" y="30" fontSize="9" fill="#f59e0b" fontWeight="700">21 EMA</text>
          <polyline
            points="16,100 62,68 92,80 142,42 186,74 218,62 274,28 336,16"
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="186" cy="64" r="4.5" fill="#10b981" stroke="#ffffff" strokeWidth="1" />
          <text x="195" y="62" fontSize="9" fill="#10b981" fontWeight="700">ENTRY</text>
        </g>
      );

    case 'vcp':
      return (
        <g>
          <line x1="56" y1="32" x2="342" y2="32" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 3" />
          <text x="60" y="25" fontSize="9" fill="#94a3b8" fontWeight="700">Pivot</text>
          <polyline
            points="16,96 58,34 94,94 138,34 166,68 202,34 222,48 254,32 294,16 336,12"
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="254" cy="24" r="4.5" fill="#10b981" stroke="#ffffff" strokeWidth="1" />
          <text x="263" y="24" fontSize="9" fill="#10b981" fontWeight="700">ENTRY</text>
        </g>
      );

    case '20d':
      return (
        <g>
          <line x1="20" y1="44" x2="342" y2="44" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 3" />
          <text x="24" y="37" fontSize="9" fill="#94a3b8" fontWeight="700">20D High</text>
          <polyline
            points="20,92 64,50 100,72 142,46 182,64 218,46 252,44 294,18 336,14"
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="252" cy="30" r="4.5" fill="#10b981" stroke="#ffffff" strokeWidth="1" />
          <text x="261" y="32" fontSize="9" fill="#10b981" fontWeight="700">ENTRY</text>
        </g>
      );

    case 'higher_low':
      return (
        <g>
          <line x1="40" y1="108" x2="276" y2="52" stroke="#f59e0b" strokeWidth="1.5" strokeDasharray="4 3" />
          <polyline
            points="18,88 54,104 106,58 148,82 206,34 242,60 304,20 338,14"
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="242" cy="60" r="4.5" fill="#10b981" stroke="#ffffff" strokeWidth="1" />
          <text x="250" y="64" fontSize="9" fill="#10b981" fontWeight="700">ENTRY</text>
        </g>
      );

    case 'squeeze':
      return (
        <g>
          <path d="M 20 26 Q 115 36, 200 54 L 245 52 L 340 16" fill="none" stroke="#94a3b8" strokeWidth="1.4" strokeDasharray="3 3" />
          <path d="M 20 104 Q 115 92, 200 70 L 245 70 L 340 96" fill="none" stroke="#94a3b8" strokeWidth="1.4" strokeDasharray="3 3" />
          <polyline
            points="20,66 60,42 98,82 140,54 180,64 218,60 250,52 298,20 338,14"
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="250" cy="40" r="4.5" fill="#10b981" stroke="#ffffff" strokeWidth="1" />
          <text x="259" y="40" fontSize="9" fill="#10b981" fontWeight="700">ENTRY</text>
        </g>
      );

    case 'macd':
      return (
        <g>
          <polyline
            points="20,56 75,48 130,52 190,46 245,36 300,18 338,14"
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <line x1="20" y1="88" x2="340" y2="88" stroke="#94a3b8" strokeWidth="1" strokeDasharray="3 3" />
          <text x="24" y="83" fontSize="8" fill="#94a3b8" fontWeight="700">Zero Line</text>
          <circle cx="245" cy="36" r="4.5" fill="#10b981" stroke="#ffffff" strokeWidth="1" />
          <text x="254" y="34" fontSize="9" fill="#10b981" fontWeight="700">ENTRY</text>
        </g>
      );

    case 'cup':
      return (
        <g>
          <line x1="40" y1="38" x2="340" y2="38" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 3" />
          <text x="44" y="31" fontSize="9" fill="#94a3b8" fontWeight="700">Neckline</text>
          <path
            d="M 22 40 C 52 108, 168 108, 198 40 L 224 54 L 252 38 L 298 18 L 336 14"
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="252" cy="38" r="4.5" fill="#10b981" stroke="#ffffff" strokeWidth="1" />
          <text x="261" y="34" fontSize="9" fill="#10b981" fontWeight="700">ENTRY</text>
        </g>
      );

    default:
      return (
        <g>
          <line x1="80" y1="48" x2="340" y2="48" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 3" />
          <polyline
            points="18,104 75,66 115,82 170,50 215,64 255,48 305,22 338,16"
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="255" cy="48" r="4.5" fill="#10b981" stroke="#ffffff" strokeWidth="1" />
          <text x="264" y="43" fontSize="9" fill="#10b981" fontWeight="700">ENTRY</text>
        </g>
      );
  }
}

export default function SetupReferenceChart({
  patternName,
  patternDetected,
  reason,
}: SetupReferenceChartProps) {
  const kind = resolveSetupKind(patternName, patternDetected, reason);

  return (
    <div className="mb-3 rounded-xl bg-gray-50 dark:bg-gray-900/70 border border-gray-200 dark:border-gray-800 p-3.5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-2">
        <span className="text-xs font-bold text-gray-800 dark:text-gray-200">
          Reference Setup: {patternName}
        </span>
        <span className="text-[11px] text-gray-500 dark:text-gray-400">
          {SETUP_NOTES[kind]}
        </span>
      </div>
      <svg
        viewBox="0 0 360 120"
        className="w-full h-24 rounded-lg bg-white dark:bg-gray-950 border border-gray-100 dark:border-gray-800/80"
        role="img"
        aria-label={`Reference Setup: ${patternName}`}
      >
        {renderSetupSvg(kind)}
      </svg>
    </div>
  );
}
