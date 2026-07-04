import torch
import torch.nn as nn
import numpy as np

# 1. 訓練資料
text = "老王在暗巷裡點燃了打火機，火光照亮了他。老王在教室裡拿起了微積分，課本難倒了他。"
chars = sorted(list(set(text)))
char_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_char = {i: ch for i, ch in enumerate(chars)}

# 建立輸入與輸出的配對 (用前 3 個字猜第 4 個字)
seq_length = 3
X_data, Y_data = [], []
for i in range(len(text) - seq_length):
    X_data.append([char_to_int[ch] for ch in text[i:i+seq_length]])
    Y_data.append(char_to_int[text[i+seq_length]])

X = torch.tensor(X_data, dtype=torch.long)
Y = torch.tensor(Y_data, dtype=torch.long)

# 2. 定義我們的 RNN 模型
class MiniRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super(MiniRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, 16) # 把字轉成矩陣
        self.rnn = nn.RNN(16, hidden_size, batch_first=True, num_layers=1) # 我們的主角 RNN！
        self.fc = nn.Linear(hidden_size, vocab_size)
        
    def forward(self, x, hidden=None):
        out = self.embedding(x)
        out, hidden = self.rnn(out, hidden)
        out = self.fc(out[:, -1, :]) # 只拿最後一個時間點的輸出
        return out, hidden

# 3. 初始化模型與設定超參數
vocab_size = len(chars)
hidden_size = 64
model = MiniRNN(vocab_size, hidden_size)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 4. 開始訓練（AI 瘋狂盲猜與更新 W 的過程）
print("AI 開始讀書特訓中...")
for epoch in range(200):
    optimizer.zero_grad()
    outputs, _ = model(X)
    loss = criterion(outputs, Y)
    loss.backward() # 這步就是 BPTT 反向傳播！
    optimizer.step() # 這步就是更新 W！
print("特訓完成！\n" + "="*30)

# 5. 測試 AI 的生成能力（給它開頭，讓它自己寫下去）
model.eval()
start_str = "老王"
input_seq = [char_to_int[ch] for ch in start_str]

print(f"給予線索：{start_str}")
print("AI 續寫：", end="")
print(start_str, end="")

for _ in range(20): # 讓 AI 連續盲猜 20 個字
    x_input = torch.tensor([input_seq], dtype=torch.long)
    with torch.no_grad():
        pred, _ = model(x_input)
    next_char_id = torch.argmax(pred).item() # 拿機率最高的字
    print(int_to_char[next_char_id], end="")
    
    # 滾動更新輸入：丟掉第一個字，加入新猜到的字，繼續傳入下一個時間點
    input_seq = input_seq[1:] + [next_char_id]
print("\n" + "="*30)