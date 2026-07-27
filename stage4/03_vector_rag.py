"""
阶段 4 · 第 3 课：向量 RAG —— 让"打车"能找到"出租车"

第 2 课的关键词检索在同义词上必然失败。
这一课换掉检索那一步：把文字变成向量，用数学距离代替字面重叠。

模型：BAAI/bge-small-zh-v1.5（首次运行会从 HuggingFace 下载 ~100MB）

RAG 三步（和第 2 课完全一样的结构，只有第 2 步换了）：
  1. 切块 + 向量化（建库，一次性）
  2. 检索：把问题也向量化，用余弦相似度找最近的块
  3. 增强：只把命中的块喂给模型

运行：python 03_vector_rag.py
"""

import os, re, sys
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(Path(__file__).parent.parent / "stage0" / ".env")

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
MODEL = "deepseek-v4-flash"
KB = Path(__file__).parent / "kb"

# 首次运行自动下载到 ~/.cache/huggingface/，之后秒加载
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"


# ============ 第 1 步：切块（和第 2 课完全相同）============

def chunk_docs() -> list[dict]:
    chunks = []
    for p in sorted(KB.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        parts = re.split(r"\n(?=#{2,3} )", text)
        for part in parts:
            part = part.strip() 
            if len(part) < 20:
                continue
            title = part.split("\n")[0].lstrip("# ").strip()
            chunks.append({"doc": p.stem, "title": title, "text": part})
    return chunks


# ============ 第 2 步：向量化 + 余弦相似度检索 ============

def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """余弦相似度：两个向量夹角的余弦值，范围 -1~1，越大越像。

    为什么用夹角而不用直线距离？
    因为我们关心的是「方向」（语义倾向），不是「长度」（文本长短）。
    一句话和一段话讲同一件事，方向该一致，长度必然不同。
    """
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)      # 归一化成单位向量
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return b @ a                                            # 单位向量点积 = 余弦值


class VectorIndex:
    """最小可用的向量库。生产环境会换成 FAISS / Chroma / pgvector，
    但内核就是这几行：存向量 + 算相似度 + 排序取 top_k。"""

    def __init__(self, chunks: list[dict], encoder: SentenceTransformer):
        self.chunks = chunks
        self.encoder = encoder
        texts = [c["text"] for c in chunks]
        # 建库：把每一块都变成向量。这一步是一次性成本
        self.vectors = encoder.encode(texts, normalize_embeddings=True,
                                      show_progress_bar=False)

    def search(self, query: str, top_k: int = 2) -> list[tuple]:
        # bge 系列的官方建议：查询侧加这个前缀能提升检索效果，文档侧不加
        q_vec = self.encoder.encode(f"为这个句子生成表示以用于检索相关文章：{query}",
                                    normalize_embeddings=True)
        scores = cosine(q_vec, self.vectors)
        idx = np.argsort(-scores)[:top_k]
        return [(float(scores[i]), self.chunks[i]) for i in idx]


# ============ 第 3 步：增强（和第 2 课完全相同）============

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
    print(f"加载 embedding 模型 {EMBED_MODEL} ...（首次会下载 ~100MB）")
    encoder = SentenceTransformer(EMBED_MODEL)
    # sentence-transformers 5.x 起改名为 get_embedding_dimension
    dim = getattr(encoder, "get_embedding_dimension", None) or encoder.get_sentence_embedding_dimension
    print(f"✅ 已加载，向量维度 = {dim()}")

    chunks = chunk_docs()
    index = VectorIndex(chunks, encoder)
    print(f"✅ 建库完成：{len(chunks)} 块 → 向量矩阵 {index.vectors.shape}\n")

    # 和第 2 课【完全相同】的四个问题，直接对比
    questions = [
        ("机票最多能报多少钱？", "关键词版：✅ 命中"),
        ("忘记打卡怎么办？", "关键词版：✅ 命中"),
        ("打车费能报多少？", "关键词版：❌ 召回 0.00，答「未提及」"),
        ("电脑丢了怎么办？", "关键词版：⚠️ 侥幸命中，正确答案只排第 2"),
    ]

    for q, note in questions:
        print(f"{'='*58}\n问：{q}\n（{note}）")
        hits = index.search(q)
        for score, c in hits:
            print(f"  召回 [{score:.3f}] {c['doc']} / {c['title']}")
        a, ptok = answer(q, hits)
        print(f"  token: {ptok}")
        print(f"  答：{a}\n")

