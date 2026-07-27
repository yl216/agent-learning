"""
RAG 内核：切块 + 向量化 + 检索。
从 03_vector_rag.py 抽出来，给后面的 agent / 评测复用。
"""

import re
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

KB = Path(__file__).parent / "kb"
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"

# bge 系列官方约定：查询侧加前缀，文档侧不加
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def chunk_docs(kb_dir: Path = KB) -> list[dict]:
    """按 markdown 标题做语义切块。"""
    chunks = []
    for p in sorted(kb_dir.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        for part in re.split(r"\n(?=#{2,3} )", text):
            part = part.strip()
            if len(part) < 20:
                continue
            chunks.append({
                "doc": p.stem,
                "title": part.split("\n")[0].lstrip("# ").strip(),
                "text": part,
            })
    return chunks


def bigrams(s: str) -> set[str]:
    """中文二元组，给关键词检索用（留着做混合检索和对照评测）。"""
    s = re.sub(r"[^\w]+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


class VectorIndex:
    """最小向量库：存向量 + 余弦 + 排序取 top_k。"""

    def __init__(self, chunks: list[dict], encoder: SentenceTransformer):
        self.chunks = chunks
        self.encoder = encoder
        self.vectors = encoder.encode(
            [c["text"] for c in chunks],
            normalize_embeddings=True, show_progress_bar=False,
        )

    def search(self, query: str, top_k: int = 3) -> list[tuple[float, dict]]:
        q = self.encoder.encode(QUERY_PREFIX + query, normalize_embeddings=True)
        scores = self.vectors @ q                      # 已归一化，点积即余弦
        idx = np.argsort(-scores)[:top_k]
        return [(float(scores[i]), self.chunks[i]) for i in idx]

    def search_keyword(self, query: str, top_k: int = 3) -> list[tuple[float, dict]]:
        """关键词版检索，用于对照评测。"""
        q = bigrams(query)
        scored = [(len(q & bigrams(c["text"])) / max(len(q), 1), c) for c in self.chunks]
        scored.sort(key=lambda x: -x[0])
        return scored[:top_k]


def build_index() -> VectorIndex:
    """加载模型 + 建库。模型加载有几秒开销，全程只做一次。"""
    encoder = SentenceTransformer(EMBED_MODEL)
    return VectorIndex(chunk_docs(), encoder)
