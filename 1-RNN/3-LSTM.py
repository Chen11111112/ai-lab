import torch
import torch.nn as nn
import numpy as np

# 1. 準備訓練資料
text = "老王在暗巷裡點燃了打火機，火光照亮了他。老王在教室裡拿起了微積分，課本難倒了他。"
chars = sorted(list(set(text)))
char_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_char = {i: ch for i, ch in enumerate(chars)}

# 配合文本長度與測試線索，把記憶長度設為 3
seq_length = 3 
X_data, Y_data = [], []
for i in range(len(text) - seq_length):
    X_data.append([char_to_int[ch] for ch in text[i:i+seq_length]])
    Y_data.append(char_to_int[text[i+seq_length]])

X = torch.tensor(X_data, dtype=torch.long)
Y = torch.tensor(Y_data, dtype=torch.long)

# 2. 使用 LSTM 模型
class MiniLSTM(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super(MiniLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, 16)
        self.rnn = nn.LSTM(16, hidden_size, batch_first=True, num_layers=1) 
        self.fc = nn.Linear(hidden_size, vocab_size)
        
    def forward(self, x, hidden=None):
        out = self.embedding(x)
        out, (h, c) = self.rnn(out, hidden) 
        out = self.fc(out[:, -1, :])
        return out, (h, c)

# 3. 初始化模型與設定超參數
vocab_size = len(chars)
hidden_size = 64
model = MiniLSTM(vocab_size, hidden_size)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 4. 開始訓練
print("AI 開始讀書特訓中...")
for epoch in range(300): # 稍微加多一點次數讓它學會複雜因果
    optimizer.zero_grad()
    outputs, _ = model(X)
    loss = criterion(outputs, Y)
    loss.backward()
    optimizer.step()
print("特訓完成！\n" + "="*30)

# 5. 測試 AI 的生成能力
model.eval()
start_str = "老王在" # 修正點：線索必須剛好符合 seq_length = 3
input_seq = [char_to_int[ch] for ch in start_str]

print(f"給予線索：{start_str}")
print("AI 續寫：", end="")
print(start_str, end="")

state = None 

for _ in range(40): 
    x_input = torch.tensor([input_seq], dtype=torch.long)
    with torch.no_grad():
        pred, state = model(x_input, state) 
        
    next_char_id = torch.argmax(pred).item()
    print(int_to_char[next_char_id], end="")
    
    input_seq = input_seq[1:] + [next_char_id] # 這裡滾動更新後，長度依然會維持 3
print("\n" + "="*30)