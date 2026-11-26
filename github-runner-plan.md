To keep manual/local runs prompting for real-world exit price confirmation while letting only the GitHub Actions runner auto-confirm paper exits, gate the bypass behind **two conditions**: GitHub's built-in `GITHUB_ACTIONS=true` flag **and** a custom GitHub Repository **Variable** (`AUTO_CONFIRM_EXITS`). That way, running `main_orchestrator.py` manually on your MacBook or via the local dashboard behaves 100% identically to today, even if someone accidentally sets that variable in a local `.env` file.

---

## Step 1: Set Up Cloud MongoDB Atlas (Before Running the Pipeline)

GitHub Actions runners are destroyed after every run, so switch the pipeline to a cloud MongoDB database instead of local `127.0.0.1:27017`:

1. Create a free **M0 Shared Cluster** (512 MB) on [MongoDB Atlas](https://www.mongodb.com/atlas) in the **Mumbai (`ap-south-1`)** region.
2. Go to **Database Access** → **Add New Database User** → create a username and password (avoid unencoded `@` or `/` characters) with **Read and write to any database**.
3. Go to **Network Access** → **Add IP Address** → select **Allow Access from Anywhere (`0.0.0.0/0`)** so GitHub's rotating runner IPs can connect.
4. Go to **Database** → **Connect** → **Drivers (Python)** and copy the SRV URI:
```text
mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority

```


5. Use a dedicated database name such as `smart_advice_paper` so your 1-month paper-trading run stays isolated from your local/backtest data.

---

## Step 2: Apply 3 Targeted Code Changes (Zero Impact on Manual Runs)

### 2A. Support Cloud MongoDB URI (`backend/config.py` & `backend/database.py`)

In **`backend/config.py`**, add `MONGODB_URI` and allow overriding worker count and capital via environment variables (falling back to your existing local defaults when unset):

```python
# Database configuration
MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_HOST = os.getenv("MONGODB_HOST", "127.0.0.1")
MONGODB_PORT = int(os.getenv("MONGODB_PORT", "27017"))
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "super_advice")

# Allow GitHub runner to scale workers down from 8 to 4
NUM_WORKER_PROCESSES = int(os.getenv("NUM_WORKER_PROCESSES", "8"))

# Inside TRADING_OPTIONS:
TRADING_OPTIONS = {
    "is_paper_trading": True,
    "initial_capital": float(os.getenv("INITIAL_CAPITAL", "10000.0")),
    "brokerage_charges": 0.0020,
    "allow_multiple_positions_same_stock": False,
    "time_stop_days": 15,
    "time_stop_min_pnl_pct": 2.0,
    "auto_execute": True,
    "circuit_breaker": False,
}

```

In **`backend/database.py`**, update `get_db()` and `get_mongodb()` to use `MONGODB_URI` when present, while keeping local `MONGODB_HOST`/`MONGODB_PORT` working unchanged:

```python
def _create_mongo_client(host=None, port=None, uri=None):
    uri = uri if uri is not None else getattr(config, "MONGODB_URI", "")
    if uri:
        return MongoClient(uri, maxPoolSize=50, serverSelectionTimeoutMS=10000)
    return MongoClient(
        host or config.MONGODB_HOST,
        port or config.MONGODB_PORT,
        maxPoolSize=50,
        serverSelectionTimeoutMS=5000,
    )


def get_db():
    """Flask-specific DB connection."""
    if "db" not in g:
        g.client = _create_mongo_client(
            host=current_app.config.get("MONGODB_HOST"),
            port=current_app.config.get("MONGODB_PORT"),
            uri=current_app.config.get("MONGODB_URI"),
        )
        g.db = g.client[current_app.config["MONGODB_DATABASE"]]
    return g.db


def get_mongodb():
    """Standalone DB connection using connection pool singleton."""
    global _standalone_client
    if _standalone_client is None:
        _standalone_client = _create_mongo_client()
    return _standalone_client[config.MONGODB_DATABASE]

```

### 2B. Auto-Confirm Exits *Only* on GitHub Runner (`backend/main_orchestrator.py`)

Add `import os` at the top of **`backend/main_orchestrator.py`**, and update `_handle_exit_confirmations(trading_opts: dict)` so auto-confirmation activates **only** in replay mode OR when **all three** of these hold: running inside GitHub Actions (`GITHUB_ACTIONS=true`), the GitHub Variable `AUTO_CONFIRM_EXITS=true` is enabled, and paper mode is active.

```python
def _is_github_paper_auto_confirm(trading_opts: dict) -> bool:
    return (
        os.getenv("GITHUB_ACTIONS", "").lower() == "true"
        and os.getenv("AUTO_CONFIRM_EXITS", "false").lower() == "true"
        and trading_opts.get("is_paper_trading", True)
    )

```

Then inside `_handle_exit_confirmations(trading_opts: dict)`, compute `auto_confirm` once at the top and swap the two `is_replay()` checks:

```python
    auto_confirm = is_replay() or _is_github_paper_auto_confirm(trading_opts)

```

* Replace `if is_replay():` (line ~71) with `if auto_confirm:`
* Replace `if not is_replay():` (line ~108) with `if not auto_confirm:`



**Resulting behavior:**

* **Manual CLI run on your MacBook:** `GITHUB_ACTIONS` is unset → asks `[?] Did you exit SYMBOL at ₹XX.XX?` exactly as before.


* **Local Next.js Dashboard run:** `GITHUB_ACTIONS` is unset → waits for your manual confirmation on the Terminal Dashboard exactly as before.


* **GitHub Actions runner (`AUTO_CONFIRM_EXITS=true` + paper mode):** Auto-confirms using the system exit price, records net proceeds in `settlement_ledger`, and never hangs.


* **Safety lock for live trading:** Even on GitHub Actions, if `is_paper_trading` is ever `False`, auto-confirm stays disabled.

### 2C. Create a Lightweight Runner Requirements File (`backend/requirements-runner.txt`)

Avoid downloading 3+ GB of `torch`/`transformers`/`stable-baselines3` from `requirements.txt` on every runner, and include `python-dotenv`, `pyarrow`, and `pymongo[srv]` needed for `.env`, parquet caching, and MongoDB Atlas:

```text
python-dotenv
pymongo[srv]
dnspython
certifi
pandas
numpy
scipy
pyarrow
yfinance
requests
beautifulsoup4
pydantic
ta-lib
vectorbt>=0.25.0
hmmlearn>=0.3.0
scikit-learn
nsetools
textblob

```

---

## Step 3: Configure GitHub Secrets & GitHub Variables

In your GitHub repository, open **Settings → Secrets and variables → Actions**. You will configure both tabs separately:

### Tab 1: **Secrets** (Sensitive Credentials)

Click **New repository secret** for each:

| Secret Name | Value | Required |
| --- | --- | --- |
| `MONGODB_URI` | Your Atlas `mongodb+srv://...` connection string | Yes |
| `TELEGRAM_BOT_TOKEN` | Your Telegram bot token for 3x/day trade & P&L alerts | Recommended |
| `TELEGRAM_ALLOWED_USER_IDS` | Your numeric Telegram chat ID | Recommended |

### Tab 2: **Variables** (Deployment / Pipeline Toggles)

Switch to the **Variables** tab and click **New repository variable** for each:

| Variable Name | Value | Purpose |
| --- | --- | --- |
| `AUTO_CONFIRM_EXITS` | `true` | Enables headless exit auto-confirmation **only** inside GitHub Actions |
| `MONGODB_DATABASE` | `smart_advice_paper` | Cloud database name for your 1-month paper test |
| `INITIAL_CAPITAL` | `10000` (or `100000`) | Paper-trading starting capital |
| `NUM_WORKER_PROCESSES` | `4` | Matches GitHub runner vCPU count |

Keeping these in **Variables** (rather than Secrets) makes them visible in the GitHub UI so you can toggle `AUTO_CONFIRM_EXITS` or adjust capital anytime without pushing a commit.

---

## Step 4: Verify Strategy Settings & Test Locally First

Before enabling the GitHub schedule, confirm your repo config is ready for a clean 1-month paper test:

* **Enabled swing strategy only:** In `backend/strategies/swing/`, ensure only your target swing strategy (e.g., `swing_trading_v2.json` or `swing_trading_v3.json`) has `"enabled": true`, and disable any testing strategies you do not want sharing the paper capital pool
* **Fast cycle settings:** Confirm `TRADING_OPTIONS["is_paper_trading"]` is `True` and `PORTFOLIO_BACKTEST_CONFIG["auto_run_on_cycle"]` is `False` in `backend/config.py` so each run finishes in ~2–3 minutes
* **Local sanity check against Atlas:** Add `MONGODB_URI` and `MONGODB_DATABASE=smart_advice_paper` to your local `backend/.env` and run `python main_orchestrator.py` once from `backend/`—confirm documents appear in Atlas **and** verify that local execution still prompts normally if a position exits



---

## Step 5: Create the GitHub Actions Workflow (3x Daily)

GitHub cron schedules run in **UTC** (IST minus 5h 30m) and can queue for 5–15 minutes during busy slots:

| Session Window | Target IST Window | Cron (UTC, Mon–Fri) | Role |
| --- | --- | --- | --- |
| **Morning** | ~9:15–9:30 AM IST | `45 3 * * 1-5` | T+1 settlement release, overnight SL/target monitor, morning scan & paper entry |
| **Mid-Day** | ~12:45–1:00 PM IST | `15 7 * * 1-5` | Trail stop-losses, catch mid-day exits, check pyramiding |
| **Pre-Close** | ~3:05–3:20 PM IST | `35 9 * * 1-5` | Final exit check & end-of-day swing breakout entries before 3:30 PM close |

Create **`.github/workflows/paper_trade_swing.yml`** in your repository root:

```yaml
name: Swing Paper Trading Orchestrator

on:
  schedule:
    # Mon-Fri: 9:15 AM IST, 12:45 PM IST, 3:05 PM IST (UTC)
    - cron: "45 3 * * 1-5"
    - cron: "15 7 * * 1-5"
    - cron: "35 9 * * 1-5"
  workflow_dispatch: # Manual trigger from Actions tab

concurrency:
  group: swing-paper-trading
  cancel-in-progress: false

jobs:
  run-orchestrator:
    runs-on: ubuntu-latest
    timeout-minutes: 15

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: "pip"
          cache-dependency-path: "backend/requirements-runner.txt"

      - name: Cache TA-Lib C library
        id: cache-talib
        uses: actions/cache@v4
        with:
          path: /usr/local/ta-lib
          key: ${{ runner.os }}-talib-0.4.0

      - name: Build & install TA-Lib C library
        if: steps.cache-talib.outputs.cache-hit != 'true'
        run: |
          wget -q http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
          tar -xzf ta-lib-0.4.0-src.tar.gz
          cd ta-lib
          ./configure --prefix=/usr/local/ta-lib
          make -j$(nproc)
          sudo make install

      - name: Link TA-Lib & install Python dependencies
        run: |
          echo "/usr/local/ta-lib/lib" | sudo tee /etc/ld.so.conf.d/talib.conf
          sudo ldconfig
          export TA_INCLUDE_PATH=/usr/local/ta-lib/include
          export TA_LIBRARY_PATH=/usr/local/ta-lib/lib
          pip install --upgrade pip
          pip install -r backend/requirements-runner.txt

      - name: Restore historical parquet cache
        uses: actions/cache@v4
        with:
          path: backend/data/historical
          key: nse-parquet-${{ github.run_id }}
          restore-keys: |
            nse-parquet-

      - name: Run Swing Trading Orchestrator (Paper Mode)
        working-directory: backend
        env:
          # Sensitive credentials from GitHub Secrets
          MONGODB_URI: ${{ secrets.MONGODB_URI }}
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_ALLOWED_USER_IDS: ${{ secrets.TELEGRAM_ALLOWED_USER_IDS }}
          # Non-sensitive deployment toggles from GitHub Variables
          # (GitHub automatically injects GITHUB_ACTIONS=true in every job)
          AUTO_CONFIRM_EXITS: ${{ vars.AUTO_CONFIRM_EXITS }}
          MONGODB_DATABASE: ${{ vars.MONGODB_DATABASE }}
          INITIAL_CAPITAL: ${{ vars.INITIAL_CAPITAL }}
          NUM_WORKER_PROCESSES: ${{ vars.NUM_WORKER_PROCESSES }}
        run: python main_orchestrator.py

```

**Quota check:** 3 runs/day × ~2–3 minutes × ~22 trading days ≈ **~150–200 minutes/month**, comfortably under GitHub's 2,000 free Linux minutes/month for private repositories.

---

## Step 6: Smoke Test & Track Your 1-Month Paper Trial

1. **Manual workflow test:** Push to GitHub → open **Actions** → select **Swing Paper Trading Orchestrator** → click **Run workflow**. Verify:
* First run builds and caches TA-Lib (~4–5 min); subsequent runs drop to ~2–3 min.
* Logs confirm `STARTING TRADING CYCLE [PAPER]` and `TRADING CYCLE COMPLETE [PAPER]` with no exit-confirmation hang.


* Telegram receives the cycle summary from `_build_and_send_telegram_summary()`.




2. **Inspect live paper results on your local UI:** Keep your local `backend/.env` pointed at the same `MONGODB_URI` and `MONGODB_DATABASE=smart_advice_paper` (without setting `GITHUB_ACTIONS`). Whenever you launch `./start.sh`, your Next.js dashboard (`http://localhost:3000`) will read live positions, activity logs, and equity directly from Atlas.


3. **30-day review:** After 20–22 trading days, review `positions` and `activity_logs` in Atlas (or your dashboard) for net realized + unrealized P&L, win rate, max drawdown, and how closely paper fills match your `Swing_Trading_v2` / `v3` backtest expectancy.



If you want to prevent mid-day or morning incomplete daily candles from opening duplicate/premature swing entries while still checking stop-losses 3x/day, we can also add a `--monitor-only` flag to `main_orchestrator.py` controlled by another GitHub Variable or cron-time check.