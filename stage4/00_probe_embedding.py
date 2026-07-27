"""探测：DeepSeek 有没有 embedding 接口？不猜，实测。"""
import os, sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(Path(__file__).parent.parent / "stage0" / ".env")

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

for name in ["deepseek-embedding", "embedding-2", "text-embedding-v1"]:
    try:
        r = client.embeddings.create(model=name, input="测试文本")
        print(f"✅ {name}: 维度 {len(r.data[0].embedding)}")
    except Exception as e:
        msg = str(e)
        # 只打印错误类型和简短信息，避免泄露任何请求细节
        print(f"❌ {name}: {type(e).__name__} - {msg[:160]}")
