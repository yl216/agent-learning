"""
阶段 4 · 第 4 课：把 RAG 接成 agent 工具

第 3 课的 RAG 是个【固定管道】：来一个问题 → 检索一次 → 回答。
这一课把检索变成【工具】，交给 agent 自己决定。多出三个能力：

  1. 自主判断要不要查    —— 无关问题不浪费检索
  2. 可以查多次          —— 一个问题涉及多个条款时，分头查
  3. 可以改写查询词再查  —— 第一次没查到，换个说法重试

这三点固定管道都做不到。这就是「RAG as a tool」和「RAG as a pipeline」的分界。

运行：python 04_rag_agent.py
"""

import os, sys
from pathlib import Path
from dotenv import load_dotenv

from agents import (
    Agent, Runner, function_tool,
    AsyncOpenAI, OpenAIChatCompletionsModel, set_tracing_disabled,
)
from rag_core import build_index

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(Path(__file__).parent.parent / "stage0" / ".env")

set_tracing_disabled(disabled=True)
client = AsyncOpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
model = OpenAIChatCompletionsModel(model="deepseek-v4-flash", openai_client=client)

print("建库中...")
INDEX = build_index()          # 全程只建一次
print(f"✅ 知识库就绪：{len(INDEX.chunks)} 块\n")

CALLS: list[str] = []          # 记录每轮检索了什么，用于观察 agent 的行为


@function_tool
def search_knowledge_base(query: str) -> str:
    """检索公司规章制度知识库，涵盖费用报销、考勤假期、IT设备与信息安全三方面规定。
    回答任何涉及公司制度、标准、额度、流程的问题前都必须先检索，不要凭常识回答。
    一个问题涉及多个方面时，可以分别检索多次。

    Args:
        query: 检索用的问题或关键词，用完整的自然语言描述效果最好
    """
    CALLS.append(query)
    hits = INDEX.search(query, top_k=3)
    print(f"  🔍 search_knowledge_base({query!r})")
    for s, c in hits:
        print(f"      [{s:.3f}] {c['doc']} / {c['title']}")
    return "\n\n".join(
        f"===== {c['doc']} / {c['title']}（相似度 {s:.2f}）=====\n{c['text']}"
        for s, c in hits
    )


agent = Agent(
    name="制度问答助手",
    instructions=(
        "你是公司制度问答助手。涉及公司规定的问题，必须先用 search_knowledge_base 检索，"
        "严格依据检索到的原文回答，不要编造或用常识补充。"
        "如果问题涉及多个制度方面（比如同时问交通和住宿），分别检索。"
        "如果检索结果不相关，换一个说法再检索一次。"
        "与公司制度无关的问题（如常识、闲聊、计算），直接回答，不要检索。"
    ),
    model=model,
    tools=[search_knowledge_base],
)


def ask(question: str, note: str = ""):
    CALLS.clear()
    print("=" * 62)
    print(f"问：{question}")
    if note:
        print(f"（{note}）")
    result = Runner.run_sync(agent, question)
    print(f"  → 本轮检索 {len(CALLS)} 次")
    print(f"答：{result.final_output}\n")


if __name__ == "__main__":
    # 1. 普通制度问题：应该检索 1 次
    ask("年假最多能有多少天？", "预期：检索 1 次")

    # 2. 无关问题：应该【不检索】—— 固定管道做不到，它一定会查一次
    ask("帮我算一下 128 乘以 64 等于多少？", "预期：0 次检索，直接回答")

    # 3. 跨制度问题：答案分散在【交通】和【住宿】两块，需要检索多次
    ask(
        "我下周去上海出差 3 天，打算买 2800 的机票、住每晚 700 的酒店，"
        "这些能全额报销吗？不能的话我要怎么办？",
        "预期：多次检索（交通 + 住宿），并指出住宿超标",
    )

    # 4. 措辞完全不贴合文档的问题：考验 agent 会不会改写查询词
    ask("我把公司笔记本弄丢了，会不会让我赔钱？", "预期：能找到设备遗失条款，答需承担残值 50%")
