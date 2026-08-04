"""
阶段 4 · 第 5 课：评测检索层

RAG 出错分两层，必须分开测：
  检索层错了 → 正确资料根本没捞到，后面的模型再强也白搭
  生成层错了 → 资料捞到了，但模型答歪了

这一课只测检索层。两个业界标准指标：

  Hit@k  命中率：正确的块有没有出现在前 k 个结果里（0 或 1）
  MRR    平均倒数排名：正确块排第 1 得 1.0，第 2 得 0.5，第 3 得 0.33，没进前 k 得 0
         —— 它比 Hit@k 更严，能区分「排第一」和「勉强挤进 top_k」

运行：python 05_eval_retrieval.py
"""

import sys
from collections import defaultdict
from rag_core import build_index
from eval_dataset import CASES

sys.stdout.reconfigure(encoding="utf-8")

TOP_K = 3


def name(chunk: dict) -> str:
    return f"{chunk['doc']} / {chunk['title']}"


def evaluate(search_fn, cases, top_k=TOP_K):
    """跑一遍评测，返回总体指标 + 每条明细。"""
    rows = []
    for c in cases:
        hits = search_fn(c["q"], top_k=top_k)
        got = [name(ch) for _, ch in hits]
        gold = set(c["gold"])

        # Hit@k：gold 全部出现在结果里才算命中（multi 类型有多个 gold）
        hit = 1.0 if gold <= set(got) else 0.0

        # MRR：取排名最靠前的那个 gold 的倒数排名
        rr = 0.0
        for rank, g in enumerate(got, 1):
            if g in gold:
                rr = 1 / rank
                break

        rows.append(dict(case=c, got=got, hit=hit, rr=rr))
    return rows


def summarize(rows, label):
    n = len(rows)
    hit = sum(r["hit"] for r in rows) / n
    mrr = sum(r["rr"] for r in rows) / n

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["case"]["type"]].append(r)

    print(f"\n【{label}】  Hit@{TOP_K} = {hit:.1%}   MRR = {mrr:.3f}")
    for t in ["literal", "synonym", "exact", "multi"]:
        rs = by_type.get(t, [])
        if rs:
            h = sum(x["hit"] for x in rs) / len(rs)
            m = sum(x["rr"] for x in rs) / len(rs)
            print(f"    {t:8} ({len(rs)}条)  Hit={h:5.1%}  MRR={m:.3f}")
    return hit, mrr


def show_failures(rows, label):
    bad = [r for r in rows if r["hit"] < 1.0]
    if not bad:
        print(f"\n  {label}：无失败用例 🎉")
        return
    print(f"\n  {label} 失败 {len(bad)}/{len(rows)} 条：")
    for r in bad:
        c = r["case"]
        print(f"    ❌ [{c['type']}] {c['q']}")
        print(f"       应命中：{c['gold']}")
        for i, g in enumerate(r["got"], 1):
            mark = "✓" if g in set(c["gold"]) else " "
            print(f"       {mark} {i}. {g}")


if __name__ == "__main__":
    print("建库中...")
    index = build_index()
    print(f"✅ {len(index.chunks)} 块，{len(CASES)} 条用例\n" + "=" * 60)

    kw = evaluate(index.search_keyword, CASES)
    vec = evaluate(index.search, CASES)

    kh, km = summarize(kw, "关键词检索")
    vh, vm = summarize(vec, "向量检索")

    print("\n" + "=" * 60)
    print(f"结论：Hit@{TOP_K} {kh:.1%} → {vh:.1%}（{vh-kh:+.1%}）"
          f"   MRR {km:.3f} → {vm:.3f}（{vm-km:+.3f}）")

    show_failures(kw, "关键词检索")
    show_failures(vec, "向量检索")
