import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 參數面板
# ==========================================
EPOCHS = 300
LEARNING_RATE = 0.002
HIDDEN_SIZE = 4
EMBEDDING_SIZE = 2
# ==========================================

# 1. 建立真實字典：加入 <EOS> 結束符號！
en_words = ["<PAD>", "What", "is", "your", "name?", "He", "played", "badminton", "in", "the", "gym", "and", "it", "tired", "him."]
en_to_int = {w: i for i, w in enumerate(en_words)}

# 加入 <EOS>，讓 AI 學會什麼時候該自己閉嘴
zh_chars = ["<PAD>", "<SOS>", "<EOS>", "你", "叫", "什", "麼", "名", "字", "？", "喊", "吃", "麵", "肉", "老", "王", "在", "體", "育", "館", "裡", "揮", "舞", "著", "羽", "毛", "球", "拍", "激", "烈", "的", "比", "賽", "累", "壞", "了", "他"]
zh_to_int = {c: i for i, c in enumerate(zh_chars)}
int_to_zh = {i: c for i, c in enumerate(zh_chars)}

# 2. 訓練資料
train_data = [
    {"en": ["What", "is", "your", "name?"], "zh": ["<SOS>", "你", "叫", "什", "麼", "名", "字", "？", "<EOS>"]},
    {"en": ["He", "played", "badminton", "in", "the", "gym"], "zh": ["<SOS>", "老", "王", "在", "體", "育", "館", "裡", "揮", "舞", "著", "羽", "毛", "球", "拍", "<EOS>"]},
    {"en": ["the", "gym", "tired", "him."], "zh": ["<SOS>", "體", "育", "館", "的", "比", "賽", "累", "壞", "了", "他", "<EOS>"]}
]

def pad_sequence(seq, to_int, max_len):
    return [to_int[w] for w in seq] + [0] * (max_len - len(seq))

X_en = torch.tensor([pad_sequence(d["en"], en_to_int, 10) for d in train_data], dtype=torch.long)
Y_zh = torch.tensor([pad_sequence(d["zh"], zh_to_int, 16) for d in train_data], dtype=torch.long)

# 3. Seq2Seq + Attention 模型
class DynamicSeq2Seq(nn.Module):
    def __init__(self, en_vocab, zh_vocab, hidden_size, embedding_size):
        super(DynamicSeq2Seq, self).__init__()
        self.hidden_size = hidden_size

        self.en_emb = nn.Embedding(en_vocab, embedding_size)
        self.zh_emb = nn.Embedding(zh_vocab, embedding_size)

        self.encoder = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.decoder = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size * 2, zh_vocab)

    def forward(self, enc_in, dec_in):
        enc_outputs, last_hidden = self.encoder(self.en_emb(enc_in))
        dec_outputs, _ = self.decoder(self.zh_emb(dec_in), last_hidden)
        attn_scores = torch.bmm(dec_outputs, enc_outputs.transpose(1, 2))
        attn_weights = F.softmax(attn_scores, dim=-1)
        context = torch.bmm(attn_weights, enc_outputs)
        combined = torch.cat((dec_outputs, context), dim=-1)
        return self.fc(combined)

model = DynamicSeq2Seq(len(en_words), len(zh_chars), HIDDEN_SIZE, EMBEDDING_SIZE)
criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 4. 【最佳化漸進式訓練】
print("⚡ 實驗 2-1：Seq2Seq + Attention 漸進式進化觀測 ⚡")
print(f"目前設定：Learning Rate={LEARNING_RATE}\n")

milestones = [1] + [int(EPOCHS * (i/7)) for i in range(1,8)]

for epoch in range(1, EPOCHS+1):
    model.train()
    optimizer.zero_grad()
    logits = model(X_en, Y_zh[:, :-1])
    loss = criterion(logits.reshape(-1, len(zh_chars)), Y_zh[:, 1:].reshape(-1))
    loss.backward()
    optimizer.step()

    if epoch in milestones:
        model.eval()
        with torch.no_grad():
            test_input = X_en[0].unsqueeze(0)
            dec_input = torch.tensor([[zh_to_int["<SOS>"]]], dtype=torch.long)
            current_translation = ""

            for _ in range(20):
                outputs = model(test_input, dec_input)
                next_id = torch.argmax(outputs[:, -1, :], dim=-1).item()

                # 如果 AI 算出來此時機率最高的是 <EOS> 符號，代表它說完話了，直接中斷退出！
                if next_id == zh_to_int["<EOS>"] or next_id == 0:
                    break

                current_translation += int_to_zh[next_id]
                dec_input = torch.cat((dec_input, torch.tensor([[next_id]])), dim=-1)

            print(f"【第 {epoch:>3} 輪特訓】Loss: {loss.item():.4f} | 翻譯 ──> {current_translation}")

print("\n 結束輸出！")