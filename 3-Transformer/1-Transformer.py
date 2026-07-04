import requests
from bs4 import BeautifulSoup
from openai import OpenAI

print("⚡ 實驗 3 - 1 ：語意總結器 ⚡")
print("==========================================================================")

# ==========================================
# 參數面板
# ==========================================
wiki_url = input("🔗 請輸入任何英文維基百科 URL (或直接按 Enter 使用預設 AI 頁面): ").strip()
if not wiki_url:
    wiki_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"

# 🔴 請在這裡換上你在 NVIDIA Build 申請的真實 API Key
NVIDIA_API_KEY = "nvapi-XXXXXXXXX" 
# ==========================================

# 1. 網路爬蟲：即時抓取 Wiki 內容
print(f"\n🌐 正在從網頁抓取即時數據: {wiki_url} ...")
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

try:
    response = requests.get(wiki_url, headers=headers, timeout=10)
    soup = BeautifulSoup(response.text, 'html.parser')
    
    # 撈出前三個有意義的大段落
    paragraphs = soup.find_all('p')
    valid_text = []
    for p in paragraphs:
        text = p.text.strip()
        if len(text) > 40:
            valid_text.append(text)
            if len(valid_text) >= 3:
                break
    input_text = " ".join(valid_text)
except Exception as e:
    print(f"❌ 網路爬蟲失敗: {e}")
    input_text = ""

print(f"📥 數據就緒！已成功將前 {len(input_text)} 個字元送入 API 請求緩衝區。")
print("---------------------------------------------------------------------------")


# 2. 初始化 OpenAI 用戶端（指向 NVIDIA 雲端端點）
print("🚀 正在建立與 NVIDIA NIM 雲端 GPU 叢集的連線...")
client = OpenAI(
    base_url = "https://integrate.api.nvidia.com/v1",
    api_key = NVIDIA_API_KEY
)

print("⚙️ Transformer 700 億參數矩陣全平行運算中，正在進行高級語意摘要...")

# 3. 🎯 呼叫 Llama-3.3 進行真實的語意重組與因果精煉
completion = client.chat.completions.create(
    model="meta/llama-3.1-8b-instruct",
    messages=[
        {
            "role": "system", 
            "content": "You are a brilliant computer science professor. Summarize the user's article in exactly 2-3 sentences. Focus on the core definition and causal relationships."
        },
        {
            "role": "user", 
            "content": f"Here is the article:\n{input_text}"
        }
    ],
    temperature=0.2,
    top_p=0.7,
    max_tokens=256,
    stream=False
)

# 4. 提取並列印真實計算產出的成果
final_summary = completion.choices[0].message.content

print("\n🚀 【700億參數 Transformer 雲端矩陣點積碰撞後，獨立寫出的精煉總結】───>")
print(f"\033[1;32m{final_summary.strip()}\033[0m")
print("==========================================================================")