"""
阶段 4 · 第 6 课：评测生成层（答案对不对）

检索层测完了，还剩一半：资料捞对了，模型答歪了怎么办？

答案判分有两种做法，这一课两种都做，然后对比：

  1. 关键词判分（rule-based）：检查答案里有没有出现关键数字/词
     优点：免费、秒出、100% 可复现
     缺点：答案换个说法就误判（比如「三千元」vs「3000」）

  2. LLM 判分（LLM-as-judge）：让另一个模型当裁判
     优点：能理解同义表达
     缺点：花钱、慢、裁判自己也会错，且不完全可复现

运行：python 06_eval_answer.py
"""

import os, sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from rag_core import build_index
from eval_dataset import CASES

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(Path(__file__).parent.parent / "stage0" / ".env")

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
MODEL = "deepseek-v4-flash"


def rag_answer(query: str, index) -> str:
    """标准 RAG：检索 + 增强 + 生成。"""
    hits = index.search(query, top_k=3)
    ctx = "\n\n".join(f"===== {c['doc']} / {c['title']} =====\n{c['text']}" for _, c in hits)
    r = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content":
                f"只根据以下资料回答，简洁作答。资料没提到的说「资料中未提及」。\n\n{ctx}"},
            {"role": "user", "content": query},
        ],
    )
    return r.choices[0].message.content


def judge_by_rule(answer: str, must: list[str]) -> bool:
    """判分法 1：关键要点是否都出现在答案里。"""
    return all(m in answer for m in must)


JUDGE_PROMPT = """你是严格的评分员。判断【回答】是否正确覆盖了【要点】。

要点是必须体现的关键信息（数字、条件、主体）。
只要要点的含义都体现了就算对，允许换一种说法表达（如「三千元」等同「3000元」）。
要点有遗漏、数字不符、或答案说「未提及」，都算错。

只输出一个词：正确 或 错误
"""


def judge_by_llm(question: str, answer: str, must: list[str]) -> bool:
    """判分法 2：让模型当裁判。"""
    r = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content":
                f"【问题】{question}\n\n【要点】{must}\n\n【回答】{answer}"},
        ],
        temperature=0,          # 判分要尽量稳定，温度拉到 0
    )
    return "正确" in r.choices[0].message.content


if __name__ == "__main__":
    print("建库中...")
    index = build_index()
    print(f"✅ 开始评测 {len(CASES)} 条\n" + "=" * 66)

    rows = []
    for i, c in enumerate(CASES, 1):
        ans = rag_answer(c["q"], index)
        by_rule = judge_by_rule(ans, c["must"])
        by_llm = judge_by_llm(c["q"], ans, c["must"])
        rows.append(dict(case=c, ans=ans, rule=by_rule, llm=by_llm))

        flag = "  " if by_rule == by_llm else "⚠️"    # 两种判分不一致，重点看
        print(f"{flag} {i:2}. 规则={'✅' if by_rule else '❌'} "
              f"LLM={'✅' if by_llm else '❌'}  [{c['type']}] {c['q']}")

    n = len(rows)
    r_acc = sum(x["rule"] for x in rows) / n
    l_acc = sum(x["llm"] for x in rows) / n
    disagree = [x for x in rows if x["rule"] != x["llm"]]

    print("=" * 66)
    print(f"规则判分准确率：{r_acc:.1%}")
    print(f"LLM 判分准确率：{l_acc:.1%}")
    print(f"两种判分不一致：{len(disagree)}/{n} 条")

    if disagree:
        print("\n【不一致的用例 —— 这里能看出两种判分各自的毛病】")
        for x in disagree:
            c = x["case"]
            print(f"\n  问：{c['q']}")
            print(f"  要点：{c['must']}")
            print(f"  规则={'✅' if x['rule'] else '❌'}  LLM={'✅' if x['llm'] else '❌'}")
            print(f"  答：{x['ans'][:200]}")
