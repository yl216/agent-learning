"""
阶段 4 · 第 2 课：手写关键词 RAG —— 以及它在哪里必然失败

你在阶段 1 写的 search_in_files，其实已经是一个原始检索器了。
这一课把它正规化成 RAG 的三个标准步骤，然后找出它的死穴。

RAG 的三步（任何 RAG 都是这三步，向量数据库只是换了第 2 步的实现）：
  1. 切块（chunk）  ：把长文档切成小段
  2. 检索（retrieve）：按问题挑出最相关的几段
  3. 增强（augment）：只把这几段塞进上下文，交给模型回答

运行：python 02_keyword_rag.py
"""

import os, re, sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(Path(__file__).parent.parent / "stage0" / ".env")

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
MODEL = "deepseek-v4-flash"
KB = Path(__file__).parent / "kb"


# ============ 第 1 步：切块 ============

def chunk_docs() -> list[dict]:
    """按 markdown 标题切块。

    为什么按标题切，而不是按固定字数切？
    因为固定字数会把一句话劈成两半，语义就断了。按标题切能保证
    每块是一个完整的小主题 —— 这叫「语义切块」。
    """
    chunks = []
    for p in sorted(KB.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        # 在 ## 或 ### 标题前切开
        parts = re.split(r"\n(?=#{2,3} )", text)
        for part in parts:
            part = part.strip()
            if len(part) < 20:          # 太短的碎片（比如只剩标题）扔掉
                continue
            title = part.split("\n")[0].lstrip("# ").strip() 
            chunks.append({"doc": p.stem, "title": title, "text": part})
    return chunks


# ============ 第 2 步：检索（关键词版）============

def bigrams(s: str) -> set[str]:
    """把中文切成相邻两字的组合。

    中文没有空格分词，"报销机票"要拆成 报销/销机/机票 这样的二元组来比对。
    这是不装分词库时的标准土办法。
    """
    s = re.sub(r"[^\w]+", "", s)          # 去掉标点空格
    return {s[i:i + 2] for i in range(len(s) - 1)}


def retrieve_keyword(query: str, chunks: list[dict], top_k: int = 2) -> list[tuple]:
    """按字面重叠度打分，取前 top_k 块。"""
    q = bigrams(query)
    scored = []
    for c in chunks:
        overlap = len(q & bigrams(c["text"]))       # 字面命中了多少个二元组
        scored.append((overlap / max(len(q), 1), c))
    scored.sort(key=lambda x: -x[0])
    return scored[:top_k]


# ============ 第 3 步：增强 ============

def answer(query: str, hits: list[tuple]) -> tuple[str, int]:
    context = "\n\n".join(f"===== {c['doc']} / {c['title']} =====\n{c['text']}" for _, c in hits)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system",
             "content": f"只根据以下资料回答。资料里没有的，直接说「资料中未提及」，不要编造。\n\n{context}"},
            {"role": "user", "content": query},
        ],
    )
    return resp.choices[0].message.content, resp.usage.prompt_tokens


if __name__ == "__main__":
    chunks = chunk_docs()
    print(f"知识库切成 {len(chunks)} 块：")
    for c in chunks:
        print(f"  [{c['doc']}] {c['title']}  ({len(c['text'])} 字符)")

    # 四个问题：前两个字面命中，后两个是同义词陷阱
    questions = [
        ("机票最多能报多少钱？", "字面命中「机票」"),
        ("忘记打卡怎么办？", "字面命中「打卡」"),
        ("打车费能报多少？", "⚠️ 制度里写的是「出租车、网约车」，没有「打车」"),
        ("电脑丢了怎么办？", "⚠️ 制度里写的是「笔记本电脑遗失」，没有「丢」"),
    ]

    for q, note in questions:
        print(f"\n{'='*58}\n问：{q}\n（{note}）")
        hits = retrieve_keyword(q, chunks)
        for score, c in hits:
            print(f"  召回 [{score:.2f}] {c['doc']} / {c['title']}")
        a, ptok = answer(q, hits)
        print(f"  token: {ptok}（对比第1课全塞: 1032）")
        print(f"  答：{a}")

