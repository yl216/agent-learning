"""
阶段 4 · 第 1 课：为什么需要 RAG

先别管向量数据库。RAG 要解决的问题非常朴素：
【知识库比上下文窗口大得多，塞不进去；就算塞得进，也贵得离谱。】

这一课不做检索，只做一件事：把「全部塞进去」的代价量化出来。

运行：python 01_why_rag.py
"""

import os, sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(Path(__file__).parent.parent / "stage0" / ".env")

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
MODEL = "deepseek-v4-flash"

KB = Path(__file__).parent / "kb"


def ask_with_everything(question: str):
    """把知识库全文塞进上下文 —— 最笨但最直观的做法。"""
    docs = []
    for p in sorted(KB.glob("*.md")):
        docs.append(f"===== {p.name} =====\n{p.read_text(encoding='utf-8')}")
    everything = "\n\n".join(docs)

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": f"根据以下资料回答问题，不要编造。\n\n{everything}"},
            {"role": "user", "content": question},
        ],
    )
    u = resp.usage
    return resp.choices[0].message.content, u.prompt_tokens, len(everything)


if __name__ == "__main__":
    q = "员工报销出差机票，最多能报多少钱？需要什么凭证？"
    answer, ptok, chars = ask_with_everything(q)

    print(f"知识库大小：{chars} 字符")
    print(f"输入 token：{ptok}")
    print(f"\n问：{q}\n答：{answer}\n")

    # 把成本推算到真实规模
    print("=" * 55)
    print("如果知识库长大，会发生什么（按当前比例线性推算）：")
    per_char = ptok / chars
    for label, size in [("现在（小玩具）", chars), ("100 页手册", 200_000),
                        ("公司全部文档", 5_000_000), ("整个部门知识库", 50_000_000)]:
        tok = int(size * per_char)
        print(f"  {label:16} {size:>10,} 字符 → {tok:>12,} token", end="")
        if tok > 128_000:
            print(f"   ❌ 超出 128K 窗口 {tok/128_000:.0f} 倍")
        else:
            print("   ✅ 塞得下")
