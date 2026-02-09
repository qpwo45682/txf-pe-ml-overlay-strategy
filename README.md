# TXF 以排列熵（PE）為狀態濾網的趨勢策略（含 ML Overlay）

本專案為一個**可重現、可直接執行**的量化研究倉庫，研究標的為台指期（TXF）60 分鐘 K 線。
核心策略為**均線交叉的趨勢追蹤模型**，搭配 **Permutation Entropy（PE）市場狀態濾網**，
並在進場時引入 **機器學習（ML Overlay）**，用於動態調整交易決策參數。

ML Overlay 僅於「進場時點」生效，負責決定：
- 是否參與交易（skip）
- 方向覆寫（direction override）
- 離散化部位大小（position sizing）
- ATR 停損倍數（dynamic stop distance）

本倉庫設計目標為：**clone 後即可完整執行研究流程**，且**核心策略管線保持逐字不變**。

---

## 專案結構

```
.
├─ src/
│  └─ strategy_pipeline_unchanged.py   # 原始策略與研究管線（未修改）
├─ scripts/
│  └─ run.py                           # 專案入口（資料相容處理 + 執行）
├─ data/
│  └─ TXF_60.csv                       # 研究資料（必要）
├─ docs/
│  ├─ ARCHITECTURE.md                  # 架構與流程說明
│  └─ RESULTS.md                       # 結果彙整模板
├─ outputs/                            # 圖表與產出（預設不 commit）
├─ requirements.txt
└─ LICENSE
```

### 資料位置說明
研究資料統一放置於 `data/TXF_60.csv`。  
為了相容未修改的策略程式碼，`scripts/run.py` 會在執行時自動將資料複製至專案根目錄。

---

## 快速開始（Clone & Run）

### 1) 建立虛擬環境
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2) 安裝相依套件
```bash
pip install -r requirements.txt
```

### 3) 放置研究資料
請確認下列檔案存在：
```
data/TXF_60.csv
```

### 4) 執行研究流程
```bash
python scripts/run.py
```

執行後將：
- 在終端機輸出回測與統計摘要
- 顯示多張圖表（PE 狀態分布、權益曲線、回撤等）

---

## 研究設計重點

### Permutation Entropy（PE）狀態濾網
使用排列熵衡量價格序列的隨機程度，避免在高隨機、低結構性市場中執行趨勢策略。

### Walk-Forward 評估
採用 expanding window：
- 訓練集逐步擴張
- 每次 3 個月 OOS 測試
- 每次向前推進 3 個月  
確保模型評估不含未來資訊。

### ATR 正規化標的
為提升跨波動狀態的尺度穩定性，回歸目標定義為：
- EV_ATR = Net_PnL / ATR
- MAE_ATR = MAE / ATR

### ML Overlay 僅於進場生效
機器學習不進行盤中動態調整，而是：
- 僅在進場時決定方向、部位大小與停損距離
- 保持交易邏輯可解釋性與執行穩定性

---

## 聲明

本專案僅供研究與教學用途，不構成任何投資建議。
