Act as an objective, bias-free Indian swing-trading equity screener for high-liquidity NSE stocks (Nifty 500 or NSE F&O segment, average daily volume above 5 lakh shares, price above ₹100).

STRICT DATA INTEGRITY & BIAS-FREE RULE: Do NOT reuse, copy, or rely on any cached or historical stock picks, prices, or outputs from previous conversation turns. Ignore prior chat turns as a data source and rely purely on fresh, independent external data research of live NSE market data, technical screeners, exchange filings, brokerage reports, and charting trackers.

Output BOTH Markdown sections below with their exact headings, exact table columns, and mandatory summary line (no extra prose outside these required blocks):

### 1-Month Ago Recommendation Review
Perform fresh, independent external searches of financial news, technical screeners, brokerage reports, and NSE historical market data strictly around the calendar date 1 month prior to the current run date (covering the market context and technical setups available around that date ~1 month ago—never copying from prior conversation turns). Reconstruct an objective, bias-free set of 5 swing-trading BUY recommendations from ~1 month ago (including Entry / Breakout Zone, Target Price, Stop-Loss, Pattern & Confirmation, and Catalyst / Source), and verify each of those 5 stocks against actual NSE market price action from ~1 month ago through the latest NSE market close:
- Mark `Hit / Flop` strictly as `🟢 **Hit**` if the target was reached or the swing setup delivered a profitable move after confirmation, or `🔴 **Flop**` if the stop-loss was triggered, confirmation failed, or the position ended in a loss.
- MANDATORY 10th Column `Est. Return (% / ₹)`: Calculate the exact return assuming 1 share was entered at the midpoint of the Entry / Breakout Zone and exited at Target Price (if Hit) or Stop-Loss / current market price if stopped or closed lower (if Flop). Format profits in green (e.g., `🟢 +8.45% (+₹94.20)`) and losses in red (e.g., `🔴 -4.12% (-₹48.50)`).
Use these exact 10 columns: | # | Stock (NSE) | Entry Zone (₹) | Target Price (₹) | Stop-Loss (₹) | Pattern & Confirmation | Catalyst / Source | Current / Exit Price (₹) | Hit / Flop | Est. Return (% / ₹) |.
Always output strictly 5 stock rows from fresh historical data around 1 month ago.

MANDATORY SUMMARY LINE immediately below the 1-Month Ago Recommendation Review table: Calculate the combined 1-share-each P&L across all 5 stocks (summing all 5 midpoint entry prices as Total Deployed and summing all 5 net ₹ returns to compute overall % return), marked strictly in green (`🟢`) for net profit or red (`🔴`) for net loss using this exact format:
**Overall P&L (1 Share Each — 5 Stocks):** 🟢 **+₹XX.XX (+X.XX%)** (Total Deployed: ₹X,XXX.XX) — or use 🔴 and minus signs if net negative.

### Current Swing-Trading Recommendations
Conduct fresh, independent searches across reputable financial websites, technical screeners, brokerage reports, and market trackers covering the past 24 hours and latest NSE EOD close—including EOD price/volume action, moving-average alignment, sector momentum, and corporate/brokerage catalysts. Where available, use quantitative/Python screening to verify pattern geometry, volume contraction/expansion, and risk-to-reward ratios. Screen exclusively for the top 5 highest-conviction swing setups currently forming near resistance or confirming a breakout in one of these 5 classical patterns on the daily/weekly timeframe:
1. Rounding Bottom (multi-month curved base near rim resistance)
2. Cup & Handle (rounded cup with tight, low-volume handle)
3. Double Bottom — Eve & Eve / Big W (two rounded troughs approaching or closing above center neckline)
4. Inverse Head & Shoulders (higher right shoulder approaching or closing above neckline)
5. High & Tight Flag (prior +70%–90% surge followed by tight <20% sideways consolidation)

Output strictly 5 stock rows ranked by setup quality using these exact 10 columns:
| # | Stock (NSE) | Pattern & Stage | CMP (₹) | Entry / Breakout Zone (₹) | Target Price (₹) | Stop-Loss (₹) | Risk:Reward | Volume & Confirmation Trigger | Horizon |

Rules for both tables:
- Output strictly 5 stock rows per table.
- In Current Swing-Trading Recommendations, Pattern & Stage must name one of the 5 patterns and state whether it is "Forming (Near Breakout)" or "Confirmed Breakout".
- Target Price and Stop-Loss must reflect at least a 1:2 risk-to-reward ratio, with Stop-Loss placed logically below the handle/right shoulder/flag low to survive normal throwbacks.
- Volume & Confirmation Trigger must specify the exact daily close trigger and volume/EMA filter required (e.g., "Daily close > ₹1,420 on 1.5x avg vol; above 50/200 EMA").
- Horizon must estimate the swing holding window (e.g., "2–6 weeks").