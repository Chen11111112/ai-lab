# AI Lab — 序列模型實驗專案

從零開始體驗 AI 如何「讀書、記憶、翻譯、理解」的教學實驗專案。依序從 **RNN → LSTM → Attention → Transformer**，由本地小模型逐步過渡到雲端大語言模型，觀察每一步的設計取捨與行為差異。

---

## 專案結構

```
ai-lab/
├── 1-RNN/
│   ├── 1-RNN.py          # 基礎 RNN 字元預測
│   ├── 2-Vanishing.py    # 長序列下的梯度消失問題
│   └── 3-LSTM.py         # LSTM 長期記憶與狀態傳遞
├── 2-Attention/
│   └── 1-Attention.py    # Seq2Seq + Attention 英翻中
├── 3-Transformer/
│   └── 1-Transformer.py  # 雲端 LLM 語意摘要
└── README.md
```

---

## 環境需求

| 項目 | 說明 |
|------|------|
| Python | 3.8 以上 |
| PyTorch | 實驗 1、2 需要 |
| 網路連線 | 實驗 3 需要（爬蟲 + API 呼叫） |
| NVIDIA API Key | 實驗 3 需要（[NVIDIA Build](https://build.nvidia.com/) 免費申請） |

### 安裝依賴

```bash
pip install torch numpy requests beautifulsoup4 openai
# 或者是python3
python3 -m pip install torch torchvision torchaudio
```

---

## 快速開始

在專案根目錄下，依序執行各實驗腳本：
(註: 若系統為python3則以下所有python指令皆必須改為python3改為)

```bash
# 實驗 1：RNN 系列
python 1-RNN/1-RNN.py
python 1-RNN/2-Vanishing.py
python 1-RNN/3-LSTM.py

# 實驗 2：Attention
python 2-Attention/1-Attention.py

# 實驗 3：Transformer（需先設定 API Key）
python 3-Transformer/1-Transformer.py
```

---

## 實驗指南

### 實驗 1-1：基礎 RNN（`1-RNN/1-RNN.py`）

**在做什麼**
- 用一段中文短文訓練一個迷你 RNN，學習「給前 3 個字，猜第 4 個字」。
- 訓練完成後，給開頭「老王」，讓 AI 自動續寫 20 個字。

**核心概念**
- `Embedding`：把字轉成向量
- `nn.RNN`：依序處理時間步，累積隱藏狀態
- `BPTT`（`loss.backward()`）：沿時間反向傳播，更新權重 W
- `optimizer.step()`：根據梯度調整參數

**觀察重點**
- 續寫內容是否出現訓練文本中的片語（如「暗巷」「打火機」「微積分」）？
- 模型能否區分兩條故事線（暗巷 vs 教室）？
- 序列長度僅 3，模型記憶很短，容易「忘記」更早的上下文。

---

### 實驗 1-2：梯度消失（`1-RNN/2-Vanishing.py`）

**在做什麼**
- 與 1-1 相同的 RNN 架構，但將 `seq_length` 從 **3 拉到 30**。
- 其餘設定（模型、訓練輪數、生成方式）幾乎相同，方便對照。

**觀察重點**
- 對比 1-1 的續寫品質：長序列下，RNN 是否更難學到有效模式？
- 生成結果是否更混亂、重複，或無法延續合理語意？
- 這正是 **梯度消失（Vanishing Gradient）** 的直觀展示：序列越長，早期時間步的梯度在反向傳播中逐漸衰減，模型難以學習遠距離依賴。

> **對照實驗建議**：先跑 1-1，再跑 1-2，比較兩次「AI 續寫」的差異。

---

### 實驗 1-3：LSTM 長期記憶（`1-RNN/3-LSTM.py`）

**在做什麼**
- 將 RNN 換成 `nn.LSTM`，引入細胞狀態（Cell State）與閘門機制。
- 生成時**保留並傳遞 hidden state**（`state` 變數），讓模型跨步驟累積記憶。
- 開頭線索改為「老王在」（長度 3，符合 `seq_length`）。

**觀察重點**
- 續寫 40 字時，是否能維持較一致的語意走向？
- 對比 1-1 同樣短序列的 RNN：LSTM 在需要跨多步推理時是否更穩定？
- 注意生成迴圈中 `state` 有沒有被正確傳入下一輪——這是 LSTM 與普通 RNN 推理時的關鍵差異。

---

### 實驗 2-1：Seq2Seq + Attention（`2-Attention/1-Attention.py`）

**在做什麼**
- 以極小規模的英翻中資料（3 句）訓練 Encoder-Decoder 模型。
- Decoder 端加入 **Attention**，讓解碼時能「回頭看」Encoder 各位置的輸出。
- 訓練過程中，在第 1、5、10、20、40、60、80、100 輪印出翻譯結果，觀察漸進式學習。

**核心概念**
- `Encoder (GRU)`：把英文句子壓成隱藏表示
- `Decoder (GRU)`：逐字產生中文
- `Attention`：`softmax(Q·K^T)` 計算權重，加權合併 Encoder 輸出作為 Context
- `<SOS>` / `<EOS>`：標記生成起點與終點

**觀察重點**

| 訓練輪次 | 預期現象 |
|----------|----------|
| 第 1 輪 | 輸出接近亂碼或重複字元 |
| 第 5–20 輪 | 開始出現正確字詞片段（如「你」「名」「字」） |
| 第 40–100 輪 | 逐漸接近完整譯句，Loss 持續下降 |

- 測試句 `"What is your name?"` 是否最終翻成「你叫什麼名字？」？
- 觀察 Loss 數值與翻譯品質的對應關係。
- 可嘗試修改 `LEARNING_RATE` 或 `EPOCHS`，觀察收斂速度變化。

---

### 實驗 3-1：Transformer 語意摘要（`3-Transformer/1-Transformer.py`）

**在做什麼**
- 從維基百科網頁即時爬取前三段文字。
- 透過 NVIDIA NIM 雲端 API，呼叫 **Llama-3.1-8B** 進行 2–3 句英文摘要。
- 體驗工業級 Transformer 的實際應用，與前面本地小模型的差異。

**使用前設定**

1. 至 [NVIDIA Build](https://build.nvidia.com/) 申請 API Key。
2. 開啟 `3-Transformer/1-Transformer.py`，將第 16 行的 `NVIDIA_API_KEY` 替換為你的金鑰：

```python
NVIDIA_API_KEY = "nvapi-你的真實金鑰"
```

3. 執行後可輸入任意英文維基百科 URL，或直接按 Enter 使用預設的 AI 條目。

**觀察重點**
- 爬蟲是否成功抓取段落（注意終端機印出的字元數）。
- 摘要是否抓住文章核心定義與因果關係（而非逐句複述）？
- 對比實驗 1、2 的「從零訓練」：雲端大模型展現的是**預訓練 + 指令微調**後的語意理解能力。
- 可嘗試不同維基頁面（如 `Machine_learning`、`Neural_network`），觀察摘要品質變化。

---

## 學習路徑建議

```
1-RNN/1-RNN.py          認識 RNN 基本運作
        ↓
1-RNN/2-Vanishing.py    理解長序列的瓶頸
        ↓
1-RNN/3-LSTM.py         認識 LSTM 如何緩解記憶問題
        ↓
2-Attention/1-Attention.py   理解 Attention 如何對齊序列
        ↓
3-Transformer/1-Transformer.py   體驗完整 Transformer 的語意能力
```

---

## 常見問題

**Q：實驗 1、2 沒有 GPU 可以跑嗎？**  
A：可以。資料量極小，CPU 即可在數秒內完成訓練。

**Q：實驗 3 出現 API 錯誤？**  
A：確認 API Key 正確、網路暢通，且 NVIDIA Build 帳戶額度未用盡。

**Q：實驗 3 爬蟲失敗？**  
A：可能是網路問題或維基頁面結構變動。腳本會在失敗時以空字串繼續，摘要品質會受影響。

**Q：想換自己的訓練文本？**  
A：修改各腳本開頭的 `text` 或 `train_data` 變數即可，其餘流程不變。

---

## 技術對照總表

| 實驗 | 模型 | 任務 | 序列長度 | 關鍵機制 |
|------|------|------|----------|----------|
| 1-1 | RNN | 字元預測 | 3 | BPTT |
| 1-2 | RNN | 字元預測 | 30 | 梯度消失 |
| 1-3 | LSTM | 字元預測 | 3 + state | 閘門、細胞狀態 |
| 2-1 | GRU + Attention | 英翻中 | 動態 | Context 加權 |
| 3-1 | Llama-3.1-8B | 語意摘要 | 數千字 | 預訓練 Transformer |
