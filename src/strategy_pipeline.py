import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import GradientBoostingRegressor

plt.rcParams["font.family"] = "Microsoft JhengHei"  # Windows 常見：微軟正黑體
plt.rcParams["axes.unicode_minus"] = False
plt.style.use("bmh")

def walk_forward_splits_by_time(
    entry_times: pd.Series,
    first_train_end="2023-01-01",
    test_months=3,
    step_months=3,
    min_test_size=20,
):
    """
    依據交易的 Entry_Time 產生 expanding walk-forward 切分：
    - 第一次 train: Entry_Time < first_train_end
    - 第一次 test : [first_train_end, first_train_end + test_months)
    - 之後每次往前 step_months，train 會擴張（含前一次 test）
    """
    # ✅ 統一轉成 datetime
    ts = pd.to_datetime(entry_times)

    # ✅ 如果有時區（tz-aware），就把時區拿掉，轉成 tz-naive
    #    這樣就能跟 Timestamp("2023-01-01") 比較
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert(None)

    # ✅ 排序（但要保留原 row index 以便回傳 train/test idx）
    ts = ts.sort_values()
    ts_df = pd.DataFrame({"Entry_Time": ts, "row_idx": ts.index})

    train_end = pd.Timestamp(first_train_end)

    while True:
        test_start = train_end
        test_end = test_start + pd.DateOffset(months=test_months)

        train_mask = ts_df["Entry_Time"] < train_end
        test_mask = (ts_df["Entry_Time"] >= test_start) & (ts_df["Entry_Time"] < test_end)

        train_rows = ts_df.loc[train_mask, "row_idx"].to_numpy()
        test_rows  = ts_df.loc[test_mask, "row_idx"].to_numpy()

        if len(test_rows) < min_test_size:
            break
        if len(train_rows) == 0:
            break

        yield train_rows, test_rows, train_end, test_start, test_end

        train_end = train_end + pd.DateOffset(months=step_months)

def size_to_contracts(pos_size: float):
    """
    pos_size: 等效大台口數（1.0 = 1口大台 = 200元/點）
    回傳：(大台口數, 小台口數)
    小台：50元/點，等效大台 0.25
    """
    eps = 1e-9
    s = float(pos_size)

    if s <= 0:
        return 0, 0

    if s < 1.0 - eps:
        mini = int(round(s / 0.25))
        return 0, mini

    big = int(np.floor(s + eps))
    rem = s - big
    mini = int(round(rem / 0.25))
    return big, mini

def in_blocked_time_range(ts: pd.Timestamp, blocked_time_ranges) -> bool:
    """
    判斷某個時間 ts 是否落在任何一個封鎖區間內
    blocked_time_ranges: list of (start_ts, end_ts) 其中 end_ts 採「包含」或「不包含」你可選
    這裡用：start <= ts <= end（包含 end）
    """
    if blocked_time_ranges is None:
        return False
    for (start, end) in blocked_time_ranges:
        if start <= ts <= end:
            return True
    return False

# =========================================================
# 0) 工具：Permutation Entropy（排列熵）
#    用來衡量序列的「隨機/混亂程度」
#    值越高通常代表越像隨機（較不適合趨勢策略）
# =========================================================
def calculate_rolling_pe(close_prices, n=4, window=50):
    x = np.array(close_prices)
    if len(x) < window:
        return np.zeros(len(x))

    # 產生長度為 n 的滑動子序列（stride trick，速度快）
    sw = np.lib.stride_tricks.as_strided(
        x, shape=(len(x) - n + 1, n), strides=(x.strides[0], x.strides[0])
    )

    # 每個子序列做 argsort -> 得到排列型態（pattern）
    patterns = np.argsort(sw, axis=1)

    # 把排列型態 hash 成單一整數，方便計數
    powers = np.power(n, np.arange(n)[::-1])
    pattern_hashes = patterns @ powers
    ps = pd.Series(pattern_hashes)

    # Shannon entropy
    def _entropy(sub_window_hashes):
        counts = np.unique(sub_window_hashes, return_counts=True)[1]
        probs = counts / counts.sum()
        return -np.sum(probs * np.log(probs))

    # 正規化：除以 log(n!)，使得 PE 落在 [0,1] 左右
    norm_factor = np.log(math.factorial(n))
    pe_series = ps.rolling(window=window).apply(_entropy, raw=True) / norm_factor

    # 因為 patterns 長度是 len(x)-n+1，所以前面補 nan 對齊 close
    return np.concatenate([np.full(n - 1, np.nan), pe_series.values])


# =========================================================
# 1) 工具：判斷「每月第三個星期二 12:45」的收盤
#    這是你的強制平倉時間點
# =========================================================
def is_third_tuesday_1245(ts: pd.Timestamp) -> bool:
    # weekday(): Monday=0, Tuesday=1 ...
    # 第三個星期二的日期落在 15~21
    return (ts.weekday() == 1) and (15 <= ts.day <= 21) and (ts.hour == 12) and (ts.minute == 45)


# =========================================================
# 2) 特徵工程：產生用於策略 & ML 的特徵
#    注意：這裡完全只用歷史資料 rolling，不看未來
# =========================================================
def prepare_data_richer(df, fast_len=4, slow_len=62, pe_window=50):
    data = df.copy()

    # ---- 時間欄位容錯：支援 DateTime 或 time ----
    if "DateTime" in data.columns:
        data["time"] = pd.to_datetime(data["DateTime"])
    elif "time" in data.columns:
        data["time"] = pd.to_datetime(data["time"])
    else:
        raise KeyError("找不到時間欄位：需要 'DateTime' 或 'time'。")

    # ---- 以 time 當 index，並排序，確保時間序正確 ----
    data = data.set_index("time").sort_index()

    close = data["close"].astype(float)
    open_ = data["open"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    volume = data["Volume"].astype(float)

    # ---- 策略核心：快慢均線 ----
    data["MA_Fast"] = close.rolling(fast_len).mean()
    data["MA_Slow"] = close.rolling(slow_len).mean()
    data["MA_Spread"] = data["MA_Fast"] - data["MA_Slow"]  # 均線差（趨勢強度/距離）

    # ---- 濾網：Permutation Entropy ----
    data["PE"] = calculate_rolling_pe(close, n=4, window=pe_window)

    # ---- ATR：用 TR rolling(14) ----
    data["TR"] = np.maximum(
        high - low,
        np.maximum(np.abs(high - close.shift(1)), np.abs(low - close.shift(1))),
    )
    data["ATR"] = pd.Series(data["TR"], index=data.index).rolling(14).mean()

    # ---- 慢均線斜率（用 ATR 正規化） ----
    data["MA_Slow_Slope_ATR"] = data["MA_Slow"].diff() / (data["ATR"] + 1e-9)

    # ---- 布林帶 zscore（用來描述過熱/偏離） ----
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    data["BB_z"] = (close - bb_mid) / (bb_std + 1e-9)

    # ---- 動能：多種回看期 ----
    for k in [1, 3, 5, 10, 20, 60]:
        data[f"Mom_{k}"] = close.pct_change(k)

    # ---- 波動：rolling log return std（未年化，純狀態特徵） ----
    logret = np.log(close / close.shift(1))
    data["RV_20"] = logret.rolling(20).std()
    data["RV_60"] = logret.rolling(60).std()

    # ---- K 棒形狀特徵：range、實體比例、上下影線比例 ----
    data["Range"] = high - low
    data["Body_Range"] = (close - open_) / (data["Range"] + 1e-9)
    data["UpperWick_R"] = (high - np.maximum(open_, close)) / (data["Range"] + 1e-9)
    data["LowerWick_R"] = (np.minimum(open_, close) - low) / (data["Range"] + 1e-9)

    # ---- 時間特徵：小時/星期幾/月 ----
    idx = data.index
    data["Hour"] = idx.hour
    data["DOW"] = idx.dayofweek
    data["Month"] = idx.month

    # RSI
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))

    # ---- 是否「每月第三個星期二12:45」 ----
    data["Is_ThirdTue1245"] = [int(is_third_tuesday_1245(ts)) for ts in idx]

    return data

# =========================================================
# 3) Base 策略回測（i+1 開盤成交一致版本）
#    目的：先產生交易清單（trade log）作為 ML 的訓練樣本
# =========================================================
def run_loop_strategy_aligned(
    df,
    pe_thresh=0.85,
    cost_per_trade=2,     # 單邊成本（出場+進場合計會扣 2*cost_per_trade）
    stop_atr_mult=5.0,    # 固定停損倍數（Base 用）
    blocked_dates=None,   # set of (YYYY, M, D) 特定日期禁止交易/強制空手
    blocked_time_ranges=None
):
    if blocked_dates is None:
        blocked_dates = set()

    times = df.index
    opens = df["open"].values
    highs = df["high"].values
    lows  = df["low"].values
    closes= df["close"].values

    mf_arr = df["MA_Fast"].values
    ms_arr = df["MA_Slow"].values
    pe_arr = df["PE"].values
    atr_arr= df["ATR"].values

    # ---- 持倉狀態 ----
    pos = 0
    entry_price = np.nan
    entry_time = None
    entry_atr = np.nan

    # ---- 權益曲線 ----
    equity = 0.0
    last_mark_price = closes[0]

    # ---- pending：在 i 收盤決策，於 i+1 開盤執行 ----
    pending = None

    trade_log = []
    equity_curve = [{"datetime": times[0], "equity": equity}]

    for i in range(1, len(df)):
        t = times[i]

        # (A) 若前一根已排程 pending，在本根「開盤時」執行（i open）
        if pending is not None:
            if pending["do_exit"]:
                # 先把持倉從 last_mark_price 結算到 exit_price
                exit_price = pending["exit_price"]
                equity += pos * (exit_price - last_mark_price)
                last_mark_price = exit_price

                # 記錄交易
                gross = (exit_price - entry_price) * pos
                cost = cost_per_trade * 2
                net = gross - cost

                trade_log.append({
                    "Entry_Time": entry_time,
                    "Exit_Time": pending["exec_time"],
                    "Type": "Long" if pos == 1 else "Short",
                    "Entry_Price": float(entry_price),
                    "Exit_Price": float(exit_price),
                    "Gross_PnL": float(gross),
                    "Cost": float(cost),
                    "Net_PnL": float(net),
                    "Exit_Reason": pending["exit_reason"],
                })

                equity -= cost

                # 清空持倉狀態
                pos = 0
                entry_price = np.nan
                entry_time = None
                entry_atr = np.nan

            if pending["do_entry"]:
                # 進場：將 mark-to-market 基準設為進場成交價
                enter_price = pending["entry_price"]
                last_mark_price = enter_price
                pos = pending["target_position"]
                entry_price = enter_price
                entry_time = pending["exec_time"]
                entry_atr = pending["entry_atr"]

            pending = None

        # (B) 本根「收盤」做 mark-to-market（把持倉結算到 close[i]）
        equity += pos * (closes[i] - last_mark_price)
        last_mark_price = closes[i]
        equity_curve.append({"datetime": t, "equity": equity})

        # 最後一根無法排程 i+1 開盤
        if i >= len(df) - 1:
            continue

        # 取當下策略需要的特徵
        mf, ms, pe, atr = mf_arr[i], ms_arr[i], pe_arr[i], atr_arr[i]
        if np.isnan(mf) or np.isnan(ms) or np.isnan(pe) or np.isnan(atr):
            continue

        # (C) 時間強制平倉：每月第三個星期二 12:45 的「收盤價立即平倉」
        if pos != 0 and is_third_tuesday_1245(t):
            gross = (closes[i] - entry_price) * pos
            cost = cost_per_trade * 2
            net = gross - cost

            trade_log.append({
                "Entry_Time": entry_time,
                "Exit_Time": t,
                "Type": "Long" if pos == 1 else "Short",
                "Entry_Price": float(entry_price),
                "Exit_Price": float(closes[i]),
                "Gross_PnL": float(gross),
                "Cost": float(cost),
                "Net_PnL": float(net),
                "Exit_Reason": "每月第三個星期二12:45收盤強制平倉",
            })

            equity -= cost
            equity_curve[-1]["equity"] = equity

            # 清空持倉
            pos = 0
            entry_price = np.nan
            entry_time = None
            entry_atr = np.nan
            continue

        # (D) 風控：停損、特定日期強制空手
        force_exit = False
        exit_reason_note = ""
        stop_loss_price = None

        # 特定日期：如果當下有持倉，則強制出場；同時禁止開新倉
        if (t.year, t.month, t.day) in blocked_dates and pos != 0:
            force_exit = True
            exit_reason_note = "特定日期強制空手"

        # 空單停損：若 high[i] >= entry + N*ATR => 觸發
        if pos == -1 and not np.isnan(entry_price) and not np.isnan(entry_atr):
            stop_loss_price = int(entry_price + stop_atr_mult * entry_atr)
            if highs[i] >= stop_loss_price:
                force_exit = True
                exit_reason_note = f"空單停損({stop_atr_mult:.0f}倍ATR)"

        # 多單停損：若 low[i] <= entry - N*ATR => 觸發
        if pos == 1 and not np.isnan(entry_price) and not np.isnan(entry_atr):
            stop_loss_price = int(entry_price - stop_atr_mult * entry_atr)
            if lows[i] <= stop_loss_price:
                force_exit = True
                exit_reason_note = f"多單停損({stop_atr_mult:.0f}倍ATR)"

        # (E) 訊號：均線交叉（快>慢做多、快<慢做空）
        raw_signal = 0
        if mf > ms:
            raw_signal = 1
        elif mf < ms:
            raw_signal = -1

        # (F) 濾網：PE < 門檻才允許交易
        is_tradeable = 1 if pe < pe_thresh else 0
        target_position = raw_signal * is_tradeable

        # 特定日期：強制空手
        if (t.year, t.month, t.day) in blocked_dates:
            target_position = 0

        # 若觸發停損/強制出場，目標也設為 0
        if force_exit:
            target_position = 0

        if pos == 0:
        # 只在「空手狀態」才禁止進場 新增
            if in_blocked_time_range(times[i+1], blocked_time_ranges):
                target_position = 0

        # (G) 若目標部位與現有部位不同 => 排程 i+1 開盤成交
        if target_position != pos:
            exec_time = times[i] #exec_time = times[i + 1]
            next_open = closes[i] #opens[i + 1]

            # 出場價預設用 next_open（與 i+1 開盤成交一致）
            exit_price = next_open
            exit_reason = "訊號反轉"

            if target_position == 0:
                exit_reason = exit_reason_note if force_exit else "濾網出場"

            # 如果是停損觸發：你原本的假設是用 stop_loss_price 成交
            if force_exit and stop_loss_price is not None:
                exit_price = stop_loss_price

            pending = {
                "exec_time": exec_time,
                "target_position": target_position,
                "do_exit": (pos != 0),
                "do_entry": (target_position != 0),
                "exit_price": exit_price,
                "exit_reason": exit_reason,
                "entry_price": next_open,
                "entry_atr": atr,  # 進場時用「當下 i 的 ATR」作為 entry_atr
            }

    trade_df = pd.DataFrame(trade_log)
    equity_df = pd.DataFrame(equity_curve).set_index("datetime")
    return trade_df, equity_df


# =========================================================
# 4) 交易路徑標記：計算每筆交易的 MAE/MFE
#    目的：讓 ML 能學「逆風通常多大」，用於動態停損
# =========================================================
def compute_trade_mae_mfe(data, trades: pd.DataFrame):
    idx = data.index
    pos_map = pd.Series(np.arange(len(idx)), index=idx)

    lows = data["low"].values
    highs = data["high"].values

    mae = np.full(len(trades), np.nan)
    mfe = np.full(len(trades), np.nan)

    for k in range(len(trades)):
        et = trades.loc[k, "Entry_Time"]
        xt = trades.loc[k, "Exit_Time"]
        typ = trades.loc[k, "Type"]
        ep = float(trades.loc[k, "Entry_Price"])

        if et not in pos_map.index or xt not in pos_map.index:
            continue

        i0 = int(pos_map.loc[et])
        i1 = int(pos_map.loc[xt])
        if i1 < i0:
            continue

        lo = float(np.min(lows[i0 : i1 + 1]))
        hi = float(np.max(highs[i0 : i1 + 1]))

        if typ == "Long":
            mae[k] = max(0.0, ep - lo)  # 最大逆風（下跌）
            mfe[k] = max(0.0, hi - ep)  # 最大順風（上漲）
        else:
            mae[k] = max(0.0, hi - ep)  # 空單最大逆風（上漲）
            mfe[k] = max(0.0, ep - lo)  # 空單最大順風（下跌）

    out = trades.copy()
    out["MAE"] = mae
    out["MFE"] = mfe
    return out


# =========================================================
# 5) 部位大小離散化（你指定的 discrete sizing）
#    只允許：[0.25,0.5,0.75,1,1.25,1.5,1.75,2]
#    並且採用「往下」找到最接近的合法值（不超過 raw_size）
# =========================================================
ALLOWED_SIZES = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])

def discretize_size(raw_size, allowed_sizes=ALLOWED_SIZES):
    """
    將連續 raw_size 轉成離散 size：
    - 不超過 raw_size 的最大合法值
    - 等同於把 raw_size 向下 floor 到最近的 allowed_sizes 格點
    """
    if raw_size <= allowed_sizes[0]:
        return float(allowed_sizes[0])
    if raw_size >= allowed_sizes[-1]:
        return float(allowed_sizes[-1])

    return float(allowed_sizes[allowed_sizes <= raw_size].max())


# =========================================================
# 6) ML Overlay 回測引擎
#    - 只有在「準備進場」時才套用 ML 計畫（方向/size/停損倍數）
# =========================================================
def run_strategy_ml_overlay(
    df,
    ml_plan: dict,        
    pe_thresh=0.85,
    cost_per_trade=3,
    base_stop_atr_mult=5.0,
    blocked_dates=None,
    blocked_time_ranges=None
):
    if blocked_dates is None:
        blocked_dates = set()

    times = df.index
    opens = df["open"].values
    highs = df["high"].values
    lows  = df["low"].values
    closes= df["close"].values

    mf_arr = df["MA_Fast"].values
    ms_arr = df["MA_Slow"].values
    pe_arr = df["PE"].values
    atr_arr= df["ATR"].values

    # ---- 持倉狀態（方向+部位大小） ----
    pos_dir = 0     # -1/0/+1
    pos_size = 0.0  # 0.25~2.0

    entry_price = np.nan
    entry_time = None
    entry_atr = np.nan
    entry_stop_mult = base_stop_atr_mult

    # ---- 權益曲線：開盤成交一致的 mark-to-market ----
    equity = 0.0
    last_mark_price = closes[0]

    pending = None
    trade_log = []
    equity_curve = [{"datetime": times[0], "equity": equity}]

    for i in range(1, len(df)):
        t = times[i]

        # (A) 若有 pending，在本根「開盤」執行（i open）
        if pending is not None:
            if pending["do_exit"]:
                exit_price = pending["exit_price"]

                # 先結算到 exit_price
                equity += (pos_dir * pos_size) * (exit_price - last_mark_price)
                last_mark_price = exit_price

                gross = (exit_price - entry_price) * (pos_dir * pos_size)

                # 成本：目前仍是每次交易固定扣
                # cost = cost_per_trade * 2 * pos_size
                big_qty, mini_qty = size_to_contracts(pos_size)
                contracts = big_qty + mini_qty
                cost = cost_per_trade * 2 * contracts
                net = gross - cost

                trade_log.append({
                    "Entry_Time": entry_time,
                    "Exit_Time": pending["exec_time"],
                    "Type": "Long" if pos_dir == 1 else "Short",
                    "Size": float(pos_size),
                    "Entry_Price": float(entry_price),
                    "Exit_Price": float(exit_price),
                    "Gross_PnL": float(gross),
                    "Cost": float(cost),
                    "Net_PnL": float(net),
                    "Exit_Reason": pending["exit_reason"],
                })

                equity -= cost

                # 清空持倉
                pos_dir = 0
                pos_size = 0.0
                entry_price = np.nan
                entry_time = None
                entry_atr = np.nan
                entry_stop_mult = base_stop_atr_mult

            if pending["do_entry"]:
                enter_price = pending["entry_price"]

                # 進場後 mark-to-market 基準改成進場價
                last_mark_price = enter_price
                pos_dir = pending["target_dir"]
                pos_size = pending["target_size"]

                entry_price = enter_price
                entry_time = pending["exec_time"]
                entry_atr = pending["entry_atr"]
                entry_stop_mult = pending["stop_mult"]

            pending = None

        # (B) 本根收盤 mark-to-market
        equity += (pos_dir * pos_size) * (closes[i] - last_mark_price)
        last_mark_price = closes[i]
        equity_curve.append({"datetime": t, "equity": equity})

        # 最後一根不能排程 i+1
        if i >= len(df) - 1:
            continue

        mf, ms, pe, atr = mf_arr[i], ms_arr[i], pe_arr[i], atr_arr[i]
        if np.isnan(mf) or np.isnan(ms) or np.isnan(pe) or np.isnan(atr):
            continue

        # (C) 時間強制平倉：每月第三個星期二 12:45 收盤價立即平倉
        if pos_dir != 0 and is_third_tuesday_1245(t):
            gross = (closes[i] - entry_price) * (pos_dir * pos_size)
            # cost = cost_per_trade * 2 * pos_size
            big_qty, mini_qty = size_to_contracts(pos_size)
            contracts = big_qty + mini_qty
            cost = cost_per_trade * 2 * contracts
            net = gross - cost

            trade_log.append({
                "Entry_Time": entry_time,
                "Exit_Time": t,
                "Type": "Long" if pos_dir == 1 else "Short",
                "Size": float(pos_size),
                "Entry_Price": float(entry_price),
                "Exit_Price": float(closes[i]),
                "Gross_PnL": float(gross),
                "Cost": float(cost),
                "Net_PnL": float(net),
                "Exit_Reason": "每月第三個星期二12:45收盤強制平倉",
            })

            equity -= cost
            equity_curve[-1]["equity"] = equity

            # 清空持倉
            pos_dir = 0
            pos_size = 0.0
            entry_price = np.nan
            entry_time = None
            entry_atr = np.nan
            entry_stop_mult = base_stop_atr_mult
            continue

        # (D) 風控：動態停損倍數 entry_stop_mult（由 ML 在進場時決定）
        force_exit = False
        exit_reason_note = ""
        stop_loss_price = None

        if (t.year, t.month, t.day) in blocked_dates and pos_dir != 0:
            force_exit = True
            exit_reason_note = "特定日期強制空手"

        # 空單停損：high[i] >= entry + stop_mult*ATR
        if pos_dir == -1 and not np.isnan(entry_price) and not np.isnan(entry_atr):
            stop_loss_price = int(entry_price + entry_stop_mult * entry_atr)
            if highs[i] >= stop_loss_price:
                force_exit = True
                exit_reason_note = f"空單停損({entry_stop_mult:.2f}倍ATR)"

        # 多單停損：low[i] <= entry - stop_mult*ATR
        if pos_dir == 1 and not np.isnan(entry_price) and not np.isnan(entry_atr):
            stop_loss_price = int(entry_price - entry_stop_mult * entry_atr)
            if lows[i] <= stop_loss_price:
                force_exit = True
                exit_reason_note = f"多單停損({entry_stop_mult:.2f}倍ATR)"

        # (E) 基礎訊號：MA 交叉
        raw_signal = 0
        if mf > ms:
            raw_signal = 1
        elif mf < ms:
            raw_signal = -1

        # (F) 濾網：PE
        is_tradeable = 1 if pe < pe_thresh else 0
        target_dir = raw_signal * is_tradeable

        # 特定日期禁止交易
        if (t.year, t.month, t.day) in blocked_dates:
            target_dir = 0

        # 觸發停損/強制出場
        if force_exit:
            target_dir = 0

        if pos_dir == 0:
            # 只在「空手狀態」才禁止進場 新增
            if in_blocked_time_range(times[i+1], blocked_time_ranges):
                target_position = 0

        # (G) 預設目標 size / stop（若 ML 沒給 plan 就用 base）
        exec_time = times[i] #times[i + 1]
        target_size = 1.0
        stop_mult = base_stop_atr_mult

        # (H) ML Overlay：只在「準備進新倉」時才套用
        if pos_dir == 0 and target_dir != 0:
            plan = ml_plan.get(exec_time, None)
            if plan is not None:
                target_dir = int(plan["dir_override"])
                target_size = float(plan["size"])
                stop_mult = float(plan["stop_mult"])

            # 若 plan 要求不做（dir=0 or size<=0）就取消進場
            if target_dir == 0 or target_size <= 0:
                target_dir = 0
                target_size = 0.0

        # (I) 排程 i+1 開盤成交
        if target_dir != pos_dir:
            next_open = closes[i] #opens[i + 1]

            # 預設出場用 next_open（開盤成交一致）
            exit_price = next_open
            exit_reason = "訊號反轉"

            if target_dir == 0 and pos_dir != 0:
                exit_reason = exit_reason_note if force_exit else "濾網出場"

            # 若是停損觸發：沿用你目前的假設 = stop_loss_price 成交
            if force_exit and stop_loss_price is not None and pos_dir != 0:
                exit_price = stop_loss_price

            pending = {
                "exec_time": exec_time,
                "do_exit": (pos_dir != 0),
                "do_entry": (target_dir != 0),
                "exit_price": exit_price,
                "exit_reason": exit_reason,
                "entry_price": next_open,
                "entry_atr": atr,
                "target_dir": target_dir,
                "target_size": target_size if target_dir != 0 else 0.0,
                "stop_mult": stop_mult,
            }

    trade_df = pd.DataFrame(trade_log)
    equity_df = pd.DataFrame(equity_curve).set_index("datetime")
    return trade_df, equity_df


# =========================================================
# 7) 主程式：讀資料 -> 做特徵 -> 跑 base -> 建 trade label -> 訓練 ML -> 產生 ml_plan -> 跑 overlay
# =========================================================
raw = pd.read_csv("TXF_60.csv")
data = prepare_data_richer(raw)

blocked = {(2025, 1, 23), (2024, 2, 5), (2023, 1, 17), (2022, 1, 26), (2021, 2, 5)}
tz = data.index.tz
blocked_time_ranges = [
    (pd.Timestamp("2025-04-07 08:45", tz=tz), pd.Timestamp("2025-04-07 12:45", tz=tz)),
    (pd.Timestamp("2025-04-10 03:00", tz=tz), pd.Timestamp("2025-04-10 12:45", tz=tz)),
]

### (1) Base Method：先產生原始交易清單
base_trades, base_eq = run_loop_strategy_aligned(
    data, 
    cost_per_trade=1.5, 
    stop_atr_mult=5.0, 
    blocked_dates=blocked,
    blocked_time_ranges=blocked_time_ranges
)
base_net = float(base_trades["Net_PnL"].sum()) if len(base_trades) else 0.0
print("Base Method Trades:", len(base_trades), "| Base Method Net PnL (points):", round(base_net, 2))

### (2) 對每筆交易計算 MAE/MFE（當作 ML label）
base_trades2 = compute_trade_mae_mfe(data, base_trades.reset_index(drop=True))

### (3) 把「進場當下」特徵 merge 到每筆 trade
feat_cols = [
    "PE","ATR","MA_Spread","MA_Slow_Slope_ATR","BB_z",
    "Mom_1","Mom_3","Mom_5","Mom_20",
    "RV_20","RV_60",
    "Range","Body_Range","UpperWick_R","LowerWick_R",
    "Hour","DOW","Month"
]
feat_cols = [c for c in feat_cols if c in data.columns]

feat_at_entry = data[feat_cols].reset_index()
feat_at_entry = feat_at_entry.rename(columns={feat_at_entry.columns[0]: "Entry_Time"})  # index 欄位改名成 Entry_Time

trade_feat = base_trades2.merge(feat_at_entry, on="Entry_Time", how="left")
trade_feat = trade_feat.dropna(subset=feat_cols + ["Net_PnL", "MAE"]).reset_index(drop=True)

### (4) 定義 ML 的回歸目標（都用 ATR 正規化，讓尺度更穩定）
trade_feat["EV_ATR"] = trade_feat["Net_PnL"] / (trade_feat["ATR"] + 1e-9)
trade_feat["MAE_ATR"] = trade_feat["MAE"] / (trade_feat["ATR"] + 1e-9)

X = trade_feat[feat_cols].values 
y_ev = trade_feat["EV_ATR"].values
y_mae = trade_feat["MAE_ATR"].values
entry_times = pd.to_datetime(trade_feat["Entry_Time"])

### (5) 2023以前訓練、OOS三個月、每次加三個月
splits = walk_forward_splits_by_time(
    entry_times=pd.to_datetime(trade_feat["Entry_Time"]),
    first_train_end="2023-01-01",
    test_months=3,
    step_months=3,
    min_test_size=20
)

best_params = dict(
    n_estimators=50,
    random_state=1
)

ev_model = GradientBoostingRegressor(**best_params)
mae_model = GradientBoostingRegressor(**best_params)

ev_oof = np.full(len(trade_feat), np.nan)
mae_oof = np.full(len(trade_feat), np.nan)
for tr_idx, te_idx, train_end, test_start, test_end in splits:
    # 取出 train / test
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_ev_tr, y_ev_te = y_ev[tr_idx], y_ev[te_idx]
    y_mae_tr, y_mae_te = y_mae[tr_idx], y_mae[te_idx]

    # fit -> predict（OOS）
    ev_model.fit(X_tr, y_ev_tr)
    ev_oof[te_idx] = ev_model.predict(X_te)

    mae_model.fit(X_tr, y_mae_tr)
    mae_oof[te_idx] = mae_model.predict(X_te)

    print(f"train periods: 2022-12-16 to {train_end.date()} | test periods: {test_start.date()} ~ {test_end.date()} "
          f"| train number={len(tr_idx)} test number={len(te_idx)}")

# (6) 產生 ml_plan：依據 OOS 預測，決定「是否做、方向、size、停損倍數」
ml_plan = {}
skip_thr = 1 # |EV_ATR| 小於此值 -> 不做
min_stop = 2.5
max_stop = 8.0

trade_dir = np.where(trade_feat["Type"].values == "Long", 1, -1)

for et, d, pev, pmae in zip(entry_times, trade_dir, ev_oof, mae_oof):
    if np.isnan(pev) or np.isnan(pmae):
        continue

    # --- 若預測期望值太小：跳過不做 ---
    if abs(pev) < skip_thr:
        ml_plan[pd.Timestamp(et)] = {"dir_override": 0, "size": 0.0, "stop_mult": 5.0}
        continue

    # --- 方向：EV>=0 -> 沿用 base 方向；EV<0 -> 反向 ---
    dir_override = int(d if pev >= 0 else -d)

    if pev >= 1:
        dir_override = int(d)
    elif pev <= -1:
        dir_override = int(-d)
    else:
        dir_override = 0

    raw_size = abs(pev) * 2
    raw_size = np.clip(raw_size, 0.25, 2)
    size = discretize_size(raw_size)  # 離散化成你指定的格點

    # --- 動態停損倍數：用預測 MAE_ATR 決定，並做上下限 ---
    stop_mult = float(np.clip(max(0.5, pmae), min_stop, max_stop))

    ml_plan[pd.Timestamp(et)] = {"dir_override": dir_override, "size": size, "stop_mult": stop_mult}

# (7) 跑 ML overlay 回測
ml_trades, ml_eq = run_strategy_ml_overlay(
    data,
    ml_plan=ml_plan,
    pe_thresh=0.85,
    cost_per_trade=1.5,
    base_stop_atr_mult=5.0,
    blocked_dates=blocked,
    blocked_time_ranges=blocked_time_ranges
)

ml_net = float(ml_trades["Net_PnL"].sum()) if len(ml_trades) else 0.0
print("\nML Method Trades:", len(ml_trades), "| ML Method Net PnL (points):", round(ml_net, 2))

# (9) 印統計量
def stats(trades):
    if len(trades) == 0:
        return {}
    win = trades["Net_PnL"] > 0
    pos_sum = trades.loc[win, "Net_PnL"].sum()
    neg_sum = trades.loc[~win, "Net_PnL"].sum()
    return {
        "trades": int(len(trades)),
        "net_pnl": float(trades["Net_PnL"].sum()),
        "avg_pnl": float(trades["Net_PnL"].mean()),
        "win_rate": float(win.mean()),
        "profit_factor": float(pos_sum / (-neg_sum + 1e-9)),
    }

print("\nBase Method:", stats(base_trades))
print("ML Method:", stats(ml_trades))


### PE狀態比較 ###
import pandas as pd, numpy as np, math, matplotlib.pyplot as plt, itertools
from matplotlib import font_manager

# -------- Font (Chinese-safe) --------
def set_cjk_font():
    preferred = [
        "Microsoft JhengHei",
        "Noto Sans CJK TC",
        "Noto Sans CJK JP",
        "PingFang TC",
        "SimHei",
        "WenQuanYi Zen Hei",
    ]
    available = set(f.name for f in font_manager.fontManager.ttflist)
    for f in preferred:
        if f in available:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False

set_cjk_font()
plt.style.use("bmh")

# -------- Load data --------
raw = pd.read_csv("TXF_60.csv")
if "DateTime" in raw.columns:
    raw["time"] = pd.to_datetime(raw["DateTime"])
elif "time" in raw.columns:
    raw["time"] = pd.to_datetime(raw["time"])
else:
    raise KeyError("找不到時間欄位")

raw = raw.set_index("time").sort_index()
close = raw["close"].astype(float)

# -------- Permutation Entropy (same as your code) --------
def calculate_rolling_pe(close_prices, n=4, window=50):
    x = np.array(close_prices)
    sw = np.lib.stride_tricks.as_strided(
        x, shape=(len(x) - n + 1, n), strides=(x.strides[0], x.strides[0])
    )
    patterns = np.argsort(sw, axis=1)
    powers = np.power(n, np.arange(n)[::-1])
    pattern_hashes = patterns @ powers
    ps = pd.Series(pattern_hashes)

    def _entropy(sub_window_hashes):
        counts = np.unique(sub_window_hashes, return_counts=True)[1]
        probs = counts / counts.sum()
        return -np.sum(probs * np.log(probs))

    norm_factor = np.log(math.factorial(n))
    pe_series = ps.rolling(window=window).apply(_entropy, raw=True) / norm_factor
    return np.concatenate([np.full(n - 1, np.nan), pe_series.values])

pe = pd.Series(calculate_rolling_pe(close.values), index=raw.index)

# -------- Ordinal pattern index (0~23) --------
n = 4
powers = np.power(n, np.arange(n)[::-1])
perms = list(itertools.permutations(range(n)))
perm_hash = np.array([np.array(p) @ powers for p in perms])
order = np.argsort(perm_hash)
hash_to_idx = {int(perm_hash[i]): int(k) for k, i in enumerate(order)}

sw = np.lib.stride_tricks.as_strided(
    close.values,
    shape=(len(close) - n + 1, n),
    strides=(close.values.strides[0], close.values.strides[0]),
)
patterns = np.argsort(sw, axis=1)
pattern_hashes = patterns @ powers
pattern_idx = np.array([hash_to_idx[int(h)] for h in pattern_hashes])

pat_time = raw.index[n - 1 :]
df_pat = pd.DataFrame(
    {"pattern": pattern_idx, "PE": pe.reindex(pat_time).values},
    index=pat_time,
).dropna()

# -------- Low / High PE regimes --------
low_thr = 0.85
high_thr = 0.9

cnt_low = (
    df_pat.loc[df_pat["PE"] <= low_thr, "pattern"]
    .value_counts()
    .reindex(range(24), fill_value=0)
)

cnt_mid = (
    df_pat.loc[df_pat["PE"].between(low_thr, high_thr), "pattern"]
    .value_counts()
    .reindex(range(24), fill_value=0)
)

cnt_high = (
    df_pat.loc[df_pat["PE"] > high_thr, "pattern"]
    .value_counts()
    .reindex(range(24), fill_value=0)
)

# -------- Plot: side-by-side bar --------
plt.figure(figsize=(10, 6))
x = np.arange(1,25)
w = 0.42

plt.bar(x - w / 2, cnt_low.values, width=w, label="PE <= 0.85")
plt.bar(x + w / 2, cnt_mid.values, width=w, label="0.85 < PE < 0.9")

plt.title("不同 Permutation Entropy 範圍下的 K 棒排列型態分布（n=4）")
plt.xlabel("Pattern Index（1–24）")
plt.ylabel("出現次數")
plt.xticks(x)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
x = np.arange(1,25)
w = 0.42

plt.bar(x - w / 2, cnt_low.values, width=w, label="PE <= 0.85")
plt.bar(x + w / 2, cnt_high.values, width=w, label="PE > 0.9")

plt.title("不同 Permutation Entropy 範圍下的 K 棒排列型態分布（n=4）")
plt.xlabel("Pattern Index（1–24）")
plt.ylabel("出現次數")
plt.xticks(x)
plt.legend()
plt.tight_layout()
plt.show()


### 權益曲線比較 ###
plt.figure(figsize=(10, 6))
plt.plot(base_trades.Exit_Time, (base_trades["Net_PnL"].cumsum()*200)/1000000, linewidth=2, label="均線交叉 + PE濾網")
plt.plot(ml_trades.Exit_Time, (ml_trades["Net_PnL"].cumsum()*200)/1000000, linewidth=2, label="均線交叉 + PE濾網 + 機器學習")
plt.title("權益曲線比較（含成本）")
plt.xlabel("時間")
plt.ylabel("累積損益（百萬）")
plt.legend()
plt.show()

### Drawdown 比較 ###
INITIAL_CAPITAL_TWD = 1000000
POINT_VALUE_TWD = 200

base_cap = INITIAL_CAPITAL_TWD + base_trades.set_index('Exit_Time')["Net_PnL"].cumsum() * POINT_VALUE_TWD
ml_cap   = INITIAL_CAPITAL_TWD + ml_trades.set_index('Exit_Time')["Net_PnL"].cumsum() * POINT_VALUE_TWD

def drawdown(cap_series):
    peak = cap_series.cummax()
    return cap_series / peak - 1.0

base_dd = drawdown(base_cap)
ml_dd   = drawdown(ml_cap)

def add_twd_cols(trades):
    if len(trades)==0:
        return trades
    out = trades.copy()
    out["Gross_PnL_TWD"] = out["Gross_PnL"] * POINT_VALUE_TWD
    out["Cost_TWD"] = out["Cost"] * POINT_VALUE_TWD
    out["Net_PnL_TWD"] = out["Net_PnL"] * POINT_VALUE_TWD
    return out

base_tr_twd = add_twd_cols(base_trades)
ml_tr_twd   = add_twd_cols(ml_trades)

# 中文圖：回撤
plt.figure(figsize=(10,6))
plt.plot(base_dd.index, base_dd.values, linewidth=1, label=f"Base Method_MDD：{str(int(min(base_dd)*100))}%")
plt.plot(ml_dd.index, ml_dd.values, linewidth=1, color='black', label=f"ML Method_MDD：{str(int(min(ml_dd)*100))}%")
plt.title("Drawdown（回撤）")
plt.xlabel("時間")
plt.ylabel("回撤比例")
plt.legend()
plt.show()

# 簡單數字總覽
def max_dd_pct(dd):
    return float(dd.min()) * 100.0

summary = pd.DataFrame({
    "Base": {
        "交易筆數": int(len(base_tr_twd)),
        "期末資金(台幣)": float(base_cap.iloc[-1]),
        "總損益(台幣)": float(base_cap.iloc[-1] - INITIAL_CAPITAL_TWD),
        "最大回撤(%)": max_dd_pct(base_dd),
    },
    "ML Overlay": {
        "交易筆數": int(len(ml_tr_twd)),
        "期末資金(台幣)": float(ml_cap.iloc[-1]),
        "總損益(台幣)": float(ml_cap.iloc[-1] - INITIAL_CAPITAL_TWD),
        "最大回撤(%)": max_dd_pct(ml_dd),
    }
}).T

summary
