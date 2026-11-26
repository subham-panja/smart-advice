import axios from 'axios';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:5001';

console.log('API Configuration:', {
  baseURL: API_BASE_URL,
  envVar: process.env.NEXT_PUBLIC_API_URL
});

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export interface StockRecommendation {
  symbol: string;
  company_name: string;
  technical_score: number;
  fundamental_score: number;
  sentiment_score: number;
  reason: string;
  backtest_cagr?: number;
  recommendation_date: string;
  combined_score: number;
  composite_score?: number;
  recommendation_strength: string;
  note?: string;
  strategy_name?: string;
  buy_price?: number;
  sell_price?: number;
  stop_loss?: number;
  suggested_quantity?: number;
  allocation_pct?: number;
  entry_atr?: number;
  rr_ratio?: number;
  pattern_detected?: string;
  setup_checklist?: Record<string, any>;
  technical_pillars?: Record<string, any>;
  is_recommended?: boolean;
  expected_return_percent?: number;
}

export interface ApiResponse<T> {
  status: 'success' | 'error';
  count?: number;
  recommendations?: T[];
  error?: string;
  message?: string;
}

export interface AnalysisConfig {
  max_stocks?: number;
  test?: boolean;
  all?: boolean;
  group?: string;
  offline?: boolean;
  verbose?: boolean;
  purge_days?: number;
  disable_volume_filter?: boolean;
}

// Get all stock recommendations
export const getRecommendations = async (): Promise<ApiResponse<StockRecommendation>> => {
  try {
    const response = await api.get('/recommendations');
    return response.data;
  } catch (error) {
    console.error('Error fetching recommendations:', error);

    // Return a user-friendly error response instead of throwing
    if (axios.isAxiosError(error)) {
      if (error.code === 'ECONNREFUSED' || error.message === 'Network Error') {
        return {
          status: 'error',
          error: 'Backend server not running. Please start the backend server.',
          recommendations: []
        };
      }
      return {
        status: 'error',
        error: error.response?.data?.error || 'Failed to fetch recommendations',
        recommendations: []
      };
    }

    return {
      status: 'error',
      error: 'An unexpected error occurred',
      recommendations: []
    };
  }
};

export const updateRecommendation = async (symbol: string, data: Record<string, any>): Promise<ApiResponse<any>> => {
  try {
    const response = await api.patch(`/recommendations/${symbol}`, data);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to update recommendation' };
    }
    return { status: 'error', error: 'An unexpected error occurred' };
  }
};

interface AnalysisResponse {
  message: string;
  config: AnalysisConfig;
}

interface HealthResponse {
  message: string;
  timestamp: string;
}

// Trigger stock analysis
export const triggerAnalysis = async (config: AnalysisConfig = {}): Promise<ApiResponse<AnalysisResponse>> => {
  try {
    const response = await api.post('/trigger-analysis', config);
    return response.data;
  } catch (error) {
    console.error('Error triggering analysis:', error);

    if (axios.isAxiosError(error)) {
      if (error.code === 'ECONNREFUSED' || error.message === 'Network Error') {
        return {
          status: 'error',
          error: 'Backend server not running. Please start the backend server.'
        };
      }
      return {
        status: 'error',
        error: error.response?.data?.error || 'Failed to start analysis'
      };
    }

    return {
      status: 'error',
      error: 'An unexpected error occurred'
    };
  }
};

// Health check
export const healthCheck = async (): Promise<ApiResponse<HealthResponse>> => {
  try {
    const response = await api.get('/');
    return response.data;
  } catch (error) {
    console.error('Error checking health:', error);

    if (axios.isAxiosError(error)) {
      if (error.code === 'ECONNREFUSED' || error.message === 'Network Error') {
        return {
          status: 'error',
          error: 'Backend server not running. Please start the backend server.'
        };
      }
      return {
        status: 'error',
        error: error.response?.data?.error || 'Health check failed'
      };
    }

    return {
      status: 'error',
      error: 'An unexpected error occurred'
    };
  }
};

// Get available symbol groups
export const getSymbolGroups = async (): Promise<ApiResponse<string>> => {
  try {
    const response = await api.get('/symbol-groups');
    return {
      status: 'success',
      count: response.data.count,
      recommendations: response.data.groups // Reusing recommendations field for simplicity in ApiResponse
    };
  } catch (error) {
    console.error('Error fetching symbol groups:', error);

    if (axios.isAxiosError(error)) {
      return {
        status: 'error',
        error: error.response?.data?.error || 'Failed to fetch symbol groups',
        recommendations: []
      };
    }

    return {
      status: 'error',
      error: 'An unexpected error occurred',
      recommendations: []
    };
  }
};

// ---------------------------------------------------------------------------
// Trading Cycle (Orchestrator)
// ---------------------------------------------------------------------------

export interface OrchestratorConfig {
  mode?: 'live' | 'replay' | 'date';
  replay_days?: number;
  date?: string;
  verbose?: boolean;
}

export const runOrchestrator = async (config: OrchestratorConfig = {}): Promise<ApiResponse<any>> => {
  try {
    const response = await api.post('/run-orchestrator', config);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to start trading cycle' };
    }
    return { status: 'error', error: 'An unexpected error occurred' };
  }
};

export const getOrchestratorStatus = async (): Promise<{ status: string; message: string }> => {
  try {
    const response = await api.get('/orchestrator-status');
    return response.data;
  } catch {
    return { status: 'error', message: 'Failed to fetch status' };
  }
};

// ---------------------------------------------------------------------------
// Positions
// ---------------------------------------------------------------------------

export interface Position {
  _id: string;
  symbol: string;
  quantity: number;
  initial_quantity?: number;
  entry_price: number;
  current_price?: number;
  total_investment: number;
  allocation_pct?: number;
  stop_loss: number;
  current_stop_loss?: number;
  target: number;
  current_target?: number;
  strategy_name: string;
  entry_date: string;
  status: string;
  adds_count?: number;
  targets_hit?: number;
  current_target_idx?: number;
  partial_exits?: any[];
  updates?: any[];
  exit_price?: number;
  exit_reason?: string;
  exit_date?: string;
  pnl_pct?: number;
  created_at: string;
  updated_at: string;
  is_paper?: boolean;
  trade_type?: string;
  note?: string;
  reason?: string;
  entry_atr?: number;
}

export interface CreatePositionData {
  symbol: string;
  quantity: number;
  entry_price: number;
  stop_loss?: number;
  target?: number;
  strategy_name?: string;
  total_investment?: number;
}

export const getPositions = async (status?: string): Promise<{ status: string; count: number; positions: Position[]; error?: string }> => {
  try {
    const params = status ? { status } : {};
    const response = await api.get('/positions', { params });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', count: 0, positions: [], error: error.response?.data?.error || 'Failed to fetch positions' };
    }
    return { status: 'error', count: 0, positions: [], error: 'Failed to connect to server' };
  }
};

export const createPosition = async (data: CreatePositionData): Promise<ApiResponse<any>> => {
  try {
    const response = await api.post('/positions', data);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to create position' };
    }
    return { status: 'error', error: 'An unexpected error occurred' };
  }
};

export const updatePosition = async (symbol: string, data: Record<string, any>): Promise<ApiResponse<any>> => {
  try {
    const response = await api.patch(`/positions/${symbol}`, data);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to update position' };
    }
    return { status: 'error', error: 'An unexpected error occurred' };
  }
};

export const closePosition = async (symbol: string): Promise<ApiResponse<any>> => {
  try {
    const response = await api.delete(`/positions/${symbol}`);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to close position' };
    }
    return { status: 'error', error: 'An unexpected error occurred' };
  }
};

export const getActivityLogs = async (symbol?: string, limit: number = 100): Promise<{ status: string; count: number; logs: any[]; error?: string }> => {
  try {
    const params: Record<string, any> = { limit };
    if (symbol) params.symbol = symbol;
    const response = await api.get('/activity-logs', { params });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', count: 0, logs: [], error: error.response?.data?.error || 'Failed to fetch activity logs' };
    }
    return { status: 'error', count: 0, logs: [], error: 'Failed to connect to server' };
  }
};

// ---------------------------------------------------------------------------
// Strategies
// ---------------------------------------------------------------------------

export interface Strategy {
  name: string;
  enabled: boolean;
  description: string;
  version: string;
  file_name: string;
  risk_per_trade_pct?: number;
  max_positions?: number;
  max_position_pct?: number;
  [key: string]: any;
}

export const getStrategies = async (): Promise<{ status: string; count: number; strategies: Strategy[]; error?: string }> => {
  try {
    const response = await api.get('/strategies');
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', count: 0, strategies: [], error: error.response?.data?.error || 'Failed to fetch strategies' };
    }
    return { status: 'error', count: 0, strategies: [], error: 'Failed to connect to server' };
  }
};

// ---------------------------------------------------------------------------
// Trading Config
// ---------------------------------------------------------------------------

export interface TradingConfig {
  is_paper_trading: boolean;
  initial_capital: number;
  brokerage_charges: number;
  auto_execute: boolean;
  circuit_breaker: boolean;
  allow_multiple_positions_same_stock?: boolean;
  time_stop_days?: number;
}

export const getTradingConfig = async (): Promise<{ status: string; config: TradingConfig; error?: string }> => {
  try {
    const response = await api.get('/settings/trading');
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', config: {} as TradingConfig, error: error.response?.data?.error || 'Failed to fetch config' };
    }
    return { status: 'error', config: {} as TradingConfig, error: 'Failed to connect to server' };
  }
};

// ---------------------------------------------------------------------------
// Cycle Stats
// ---------------------------------------------------------------------------

export interface CycleStats {
  open_positions: number;
  total_invested: number;
  cash_remaining: number;
  total_equity: number;
  pnl_pct: number;
  initial_capital: number;
}

export const getCycleStats = async (): Promise<{ status: string; error?: string } & Partial<CycleStats>> => {
  try {
    const response = await api.get('/cycle-stats');
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to fetch stats' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export interface DashboardStats {
  portfolio: {
    total_equity: number;
    total_invested: number;
    cash_remaining: number;
    deployed_pct: number;
    initial_capital: number;
    total_pnl: number;
    pnl_pct: number;
    realized_pnl: number;
    unrealized_pnl: number;
    open_positions: number;
    total_trades: number;
  };
  performance: {
    win_rate: number;
    profit_factor: number;
    avg_win_pct: number;
    avg_loss_pct: number;
    wins: number;
    losses: number;
    total_closed: number;
  };
  today: {
    trades_opened: number;
    pyramids_added: number;
    sl_trails: number;
    targets_hit: number;
    positions_closed: number;
  };
  positions: Array<{
    symbol: string;
    quantity: number;
    entry_price: number;
    current_price: number;
    total_investment: number;
    unrealized_pnl: number;
    pnl_pct: number;
    stop_loss: number;
    target: number;
    adds_count: number;
    strategy: string;
    note?: string;
    reason?: string;
    entry_atr?: number;
  }>;
  activity_feed: Array<{
    symbol: string;
    action: string;
    timestamp: string;
    details: Record<string, any>;
  }>;
}

export const getDashboardStats = async (): Promise<{ status: string; error?: string } & Partial<DashboardStats>> => {
  try {
    const response = await api.get('/dashboard-stats');
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to fetch dashboard stats' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export interface DailyEarningRecord {
  date: string;
  portfolio_value: number;
  daily_pnl: number;
  daily_pnl_pct: number;
  cash_balance: number;
  open_positions: number;
  drawdown_pct: number;
}

export interface DailyEarningsResponse {
  status: string;
  error?: string;
  daily_records: DailyEarningRecord[];
  summary: {
    total_days: number;
    total_net_pnl: number;
    up_days: number;
    down_days: number;
    win_rate: number;
    best_day_pnl: number;
    worst_day_pnl: number;
  };
}

export const getDailyEarnings = async (params?: {
  days?: number;
  start_date?: string;
  end_date?: string;
  session_id?: string;
}): Promise<DailyEarningsResponse> => {
  try {
    const response = await api.get('/daily-earnings', { params });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return {
        status: 'error',
        error: error.response?.data?.error || 'Failed to fetch daily earnings',
        daily_records: [],
        summary: { total_days: 0, total_net_pnl: 0, up_days: 0, down_days: 0, win_rate: 0, best_day_pnl: 0, worst_day_pnl: 0 },
      };
    }
    return {
      status: 'error',
      error: 'Failed to connect to server',
      daily_records: [],
      summary: { total_days: 0, total_net_pnl: 0, up_days: 0, down_days: 0, win_rate: 0, best_day_pnl: 0, worst_day_pnl: 0 },
    };
  }
};

export interface StockCandle {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export const getStockCandles = async (symbol: string, days: number = 35): Promise<{ status: string; candles: StockCandle[]; symbol?: string; error?: string }> => {
  try {
    const cleanSym = symbol.replace(/\.0+$/, '').trim();
    const response = await api.get(`/stock-candles/${cleanSym}`, { params: { days } });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to fetch stock candles', candles: [] };
    }
    return { status: 'error', error: 'Failed to connect to server', candles: [] };
  }
};

export interface BacktestSessionSummary {
  cagr?: number;
  total_return_pct?: number;
  sharpe_ratio?: number;
  max_drawdown_pct?: number;
  win_rate?: number;
  profit_factor?: number;
  total_trades?: number;
  expectancy?: number;
  avg_positions_held?: number;
  initial_capital?: number;
  final_portfolio_value?: number;
  cash_remaining?: number;
  date_range?: {
    start_date?: string;
    end_date?: string;
  };
}

export interface BacktestYearlyBreakdownItem {
  year: string;
  display_year: string;
  return_pct: number;
  start_portfolio_value: number;
  end_portfolio_value: number;
  peak_portfolio_value?: number;
  trough_portfolio_value?: number;
  max_drawdown_pct: number;
  trading_days: number;
  total_events: number;
  buys_count?: number;
  pyramids_count?: number;
  exits_count: number;
  winning_exits?: number;
  losing_exits?: number;
  win_rate: number;
  realized_pnl: number;
  market_context: string;
  market_badge?: string;
  regime?: string;
  best_trade?: {
    symbol: string;
    pnl: number;
    pnl_pct: number;
    exit_date?: string;
    exit_reason?: string;
  } | null;
  worst_trade?: {
    symbol: string;
    pnl: number;
    pnl_pct: number;
    exit_date?: string;
    exit_reason?: string;
  } | null;
  top_gainers?: Array<{ symbol: string; pnl: number }>;
}

export interface BacktestSession {
  _id: string;
  session_type: string;
  session_name: string;
  strategy_name: string;
  status: string;
  created_at: string;
  completed_at?: string;
  date_range?: {
    start_date?: string;
    end_date?: string;
  };
  summary_metrics?: BacktestSessionSummary;
  total_return_pct?: number;
  cagr?: number;
  sharpe_ratio?: number;
  max_drawdown_pct?: number;
  win_rate?: number;
  profit_factor?: number;
  total_trades?: number;
  initial_capital?: number;
  final_portfolio_value?: number;
  total_symbols?: number;
  strategy_config_snapshot?: Record<string, any>;
  capital_config?: Record<string, any>;
  execution_summary?: {
    total_events: number;
    unique_symbols_traded: number;
    trade_types: Record<string, number>;
    entry_patterns: Record<string, number>;
    exit_reasons: Record<string, number>;
  };
  yearly_breakdown?: BacktestYearlyBreakdownItem[];
  ultimate_phases?: any;
  timeframe?: string;
  category?: 'swing' | 'intraday';
  is_intraday?: boolean;
  confidence_score?: {
    total_score: number;
    confidence_level: string;
    realistic_cagr: number;
    edge_verified: boolean;
    component_scores?: Record<string, number>;
  };
}

export interface BacktestTrade {
  _id: string;
  session_id: string;
  symbol: string;
  trade_type: 'BUY' | 'PYRAMID_ADD' | 'PARTIAL_SELL' | 'SELL' | string;
  entry_date: string;
  entry_price: number;
  exit_date?: string | null;
  exit_price?: number | null;
  quantity: number;
  position_value?: number;
  allocation_pct?: number;
  stop_loss?: number;
  target?: number;
  pnl?: number;
  pnl_pct?: number;
  exit_reason?: string | null;
  entry_pattern?: string | null;
  portfolio_value_at_entry?: number;
  cash_balance_at_entry?: number;
  open_positions_count_at_entry?: number;
  created_at?: string;
}

export interface BacktestTradesResponse {
  status: 'success' | 'error';
  trades: BacktestTrade[];
  total: number;
  page: number;
  limit: number;
  total_pages: number;
  error?: string;
}

export interface BacktestSymbolSummary {
  symbol: string;
  total_events: number;
  total_pnl: number;
  buys: number;
  pyramids: number;
  sells: number;
  win_rate: number;
  winning_exits: number;
  losing_exits: number;
  first_date?: string;
  last_date?: string;
}

export const getBacktestSessions = async (): Promise<{ status: string; sessions: BacktestSession[]; count: number; error?: string }> => {
  try {
    const response = await api.get('/backtests');
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', sessions: [], count: 0, error: error.response?.data?.error || 'Failed to fetch backtest sessions' };
    }
    return { status: 'error', sessions: [], count: 0, error: 'Failed to connect to server' };
  }
};

export const getBacktestSession = async (sessionId: string): Promise<{ status: string; session?: BacktestSession; error?: string }> => {
  try {
    const response = await api.get(`/backtests/${sessionId}`);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to fetch backtest session details' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export const getBacktestTrades = async (
  sessionId: string,
  params: {
    symbol?: string;
    search?: string;
    trade_type?: string;
    exit_reason?: string;
    pattern?: string;
    outcome?: string;
    page?: number;
    limit?: number;
    sort_by?: string;
    sort_dir?: string;
  } = {}
): Promise<BacktestTradesResponse> => {
  try {
    const response = await api.get(`/backtests/${sessionId}/trades`, { params });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return {
        status: 'error',
        trades: [],
        total: 0,
        page: 1,
        limit: 50,
        total_pages: 0,
        error: error.response?.data?.error || 'Failed to fetch trades',
      };
    }
    return {
      status: 'error',
      trades: [],
      total: 0,
      page: 1,
      limit: 50,
      total_pages: 0,
      error: 'Failed to connect to server',
    };
  }
};

export const getBacktestSymbols = async (
  sessionId: string
): Promise<{ status: string; symbols: BacktestSymbolSummary[]; count: number; error?: string }> => {
  try {
    const response = await api.get(`/backtests/${sessionId}/symbols`);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', symbols: [], count: 0, error: error.response?.data?.error || 'Failed to fetch symbol summaries' };
    }
    return { status: 'error', symbols: [], count: 0, error: 'Failed to connect to server' };
  }
};

export const getBacktestYearlyBreakdown = async (
  sessionId: string
): Promise<{ status: string; breakdown: BacktestYearlyBreakdownItem[]; count: number; error?: string }> => {
  try {
    const response = await api.get(`/backtests/${sessionId}/yearly`);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', breakdown: [], count: 0, error: error.response?.data?.error || 'Failed to fetch yearly breakdown' };
    }
    return { status: 'error', breakdown: [], count: 0, error: 'Failed to connect to server' };
  }
};

export const deleteBacktestSession = async (
  sessionId: string
): Promise<{ status: string; message?: string; error?: string }> => {
  try {
    const response = await api.delete(`/backtests/${sessionId}`);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to delete session' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export const runIntradayBacktest = async (params?: {
  strategy?: string;
  period?: string;
  symbols?: string[];
}): Promise<{ status: string; message?: string; session_id?: string; results?: any; error?: string }> => {
  try {
    const response = await api.post('/backtests/run-intraday', params || {});
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to trigger intraday backtest' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

// ---------------------------------------------------------------------------
// Intraday Trading APIs
// ---------------------------------------------------------------------------

export interface IntradayClock {
  current_time_ist: string;
  market_open: string;
  trading_start: string;
  no_new_entries: string;
  auto_square_off: string;
  market_close: string;
  phase: string;
  is_market_open: boolean;
}

export interface IntradayDayStats {
  realized_pnl: number;
  unrealized_pnl: number;
  total_pnl: number;
  open_count: number;
  max_positions: number;
  positions_available: number;
  capital_deployed: number;
  circuit_breaker_active: boolean;
  max_daily_loss_pct: number;
  auto_square_off_time: string;
}

export interface IntradayStatusResponse {
  status: string;
  clock: IntradayClock;
  stats: IntradayDayStats;
  error?: string;
}

export interface IntradayPosition {
  _id: string;
  symbol: string;
  quantity: number;
  initial_quantity: number;
  entry_price: number;
  current_price: number;
  stop_loss: number;
  target_1: number;
  target_2: number;
  pattern: string;
  reason?: string;
  note?: string;
  status: 'OPEN' | 'CLOSED';
  t1_hit?: boolean;
  sl_trailed_to_breakeven?: boolean;
  entry_trigger_price?: number;
  holding_advice?: {
    max_holding_hours: number;
    auto_square_off_time: string;
    recommended_action: string;
    entry_range?: number[];
  };
  holding_time_elapsed?: string;
  time_remaining_until_1515?: string;
  minutes_remaining_until_1515?: number;
  holding_time_minutes?: number;
  total_investment: number;
  unrealized_pnl: number;
  realized_pnl: number;
  pnl_pct: number;
  entry_time: string;
  exit_price?: number;
  exit_reason?: string;
  created_at: string;
  updated_at: string;
  closed_at?: string;
}

export interface IntradaySignal {
  symbol: string;
  signal: 'BUY' | 'HOLD';
  pattern: string;
  all_gates_passed: boolean;
  confluence_score: number;
  current_price: number;
  current_vwap: number;
  entry_trigger_price?: number;
  holding_advice?: {
    max_holding_hours: number;
    auto_square_off_time: string;
    recommended_action: string;
    entry_range?: number[];
  };
  holding_time_elapsed?: string;
  time_remaining_until_1515?: string;
  minutes_remaining_until_1515?: number;
  holding_time_minutes?: number;
  t1_hit?: boolean;
  sl_trailed_to_breakeven?: boolean;
  cpr: {
    pivot: number;
    tc: number;
    bc: number;
    is_narrow: boolean;
    cpr_width_pct: number;
  };
  orb: {
    orb_high: number;
    orb_low: number;
    orb_range: number;
  };
  atr_5m: number;
  stop_loss: number;
  target_1: number;
  target_2: number;
  rr_ratio: number;
  volume_ratio: number;
  reason: string;
}

export const getIntradayStatus = async (): Promise<IntradayStatusResponse> => {
  try {
    const response = await api.get('/intraday/status');
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return {
        status: 'error',
        clock: {
          current_time_ist: '--:--',
          market_open: '09:15',
          trading_start: '09:30',
          no_new_entries: '14:45',
          auto_square_off: '15:15',
          market_close: '15:30',
          phase: 'OFFLINE',
          is_market_open: false,
        },
        stats: {
          realized_pnl: 0,
          unrealized_pnl: 0,
          total_pnl: 0,
          open_count: 0,
          max_positions: 3,
          positions_available: 3,
          capital_deployed: 0,
          circuit_breaker_active: false,
          max_daily_loss_pct: 2,
          auto_square_off_time: '15:15',
        },
        error: error.response?.data?.error || 'Failed to fetch intraday status',
      };
    }
    return {
      status: 'error',
      clock: {} as any,
      stats: {} as any,
      error: 'Failed to connect to server',
    };
  }
};

export const getIntradayConfig = async (): Promise<{ status: string; config?: any; error?: string }> => {
  try {
    const response = await api.get('/intraday/config');
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to fetch intraday config' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export const updateIntradayConfig = async (payload: any): Promise<{ status: string; message?: string; error?: string }> => {
  try {
    const response = await api.patch('/intraday/config', payload);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to update intraday config' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export const getIntradayPositions = async (
  status?: string
): Promise<{ status: string; count: number; positions: IntradayPosition[]; error?: string }> => {
  try {
    const params = status ? { status } : {};
    const response = await api.get('/intraday/positions', { params });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', count: 0, positions: [], error: error.response?.data?.error || 'Failed to fetch intraday positions' };
    }
    return { status: 'error', count: 0, positions: [], error: 'Failed to connect to server' };
  }
};

export const createIntradayPosition = async (data: Partial<IntradayPosition>): Promise<{ status: string; position?: IntradayPosition; error?: string }> => {
  try {
    const response = await api.post('/intraday/positions', data);
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to create intraday position' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export const squareOffAllIntraday = async (reason?: string): Promise<{ status: string; message?: string; closed_count?: number; error?: string }> => {
  try {
    const response = await api.post('/intraday/square-off-all', { reason });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to square off intraday positions' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export const closeIntradayPosition = async (positionId: string, reason?: string): Promise<{ status: string; position?: IntradayPosition; error?: string }> => {
  try {
    const response = await api.post(`/intraday/positions/${positionId}/close`, { reason });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', error: error.response?.data?.error || 'Failed to close intraday position' };
    }
    return { status: 'error', error: 'Failed to connect to server' };
  }
};

export const getIntradaySignals = async (): Promise<{ status: string; count: number; signals: IntradaySignal[]; error?: string }> => {
  try {
    const response = await api.get('/intraday/signals');
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      return { status: 'error', count: 0, signals: [], error: error.response?.data?.error || 'Failed to fetch intraday signals' };
    }
    return { status: 'error', count: 0, signals: [], error: 'Failed to connect to server' };
  }
};

