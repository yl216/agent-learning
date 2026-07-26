"""
阶段 2 · 加餐：手写"摘要压缩"上下文管理
当对话历史太长时，把旧消息让模型总结成一段摘要，替换掉原文，
既省 token 又不像滑动窗口那样彻底失忆。

你的任务：实现 summarize_history()（核心）。
运行：python 04_summarize.py
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-v4-flash"

SYSTEM = {"role": "system", "content": "你是知识助手，回答详细。"}

TURNS = [
    "介绍一下 Python 的历史。",
    "它和 Java 的主要区别？",
    "讲讲 Python 的装饰器。",
    "再讲讲生成器。",
    "async/await 是怎么回事？",
    "我问的第一个问题是什么？",   # 测试：摘要压缩后还记不记得开头
]


def chat_once(messages: list) -> tuple[str, int]:
    resp = client.chat.completions.create(model=MODEL, messages=messages)
    return resp.choices[0].message.content, resp.usage.prompt_tokens


# ============ 核心：你要实现的摘要压缩 ============
def summarize_history(messages: list, keep_recent: int = 2) -> list:
    """
    把 messages 压缩成：[system, 摘要消息, 最近keep_recent条]

    步骤（伪代码，你来翻译成 Python）：
      1. 取出 system   = messages[0]
      2. 取出 recent   = messages[-keep_recent:]        # 最近要保留原文的
      3. 取出 old      = messages[1:-keep_recent]        # 中间要被压缩的旧消息
      4. 如果 old 为空（对话还很短），无需压缩，直接返回 messages
      5. 把 old 拼成一段文本，调用模型让它总结成要点
         —— 提示：再发一次 chat_once，messages 形如：
            [{"role":"system","content":"你是对话摘要器，用要点概括下面的对话，保留关键事实。"},
             {"role":"user","content": old 拼成的文本}]
      6. 把摘要包装成一条消息：
            summary_msg = {"role":"system","content": "【前情摘要】" + 摘要文本}
      7. 返回 [system, summary_msg] + recent

    # TODO：把上面 7 步写成代码
    """
    # 你的代码 ↓↓↓
    system = messages[0]
    recent = messages[-keep_recent:]
    old = messages[1:-keep_recent]
    if not old:
        return messages
    old_text = "\n".join(f"{msg['role']}: {msg['content']}" for msg in old)
    summary, _ = chat_once([
        {"role": "system", "content": "你是对话摘要器。用要点概括下面的对话，""必须按顺序完整保留【用户依次问了哪些问题】，以及每个回答的关键结论。"},
        {"role": "user", "content": old_text}
    ])
    summary_msg = {"role": "system", "content": "【前情摘要】" + summary}
    return [system, summary_msg] + recent
    # 你的代码 ↑↑↑


def run():
    history = [SYSTEM]
    for i, question in enumerate(TURNS, 1):
        history.append({"role": "user", "content": question})

        # 当历史超过一定长度就压缩（这里设：消息数 > 6 就触发）
        if len(history) > 6:
            print(f"  ↻ 历史过长（{len(history)}条），触发摘要压缩...")
            history = summarize_history(history)
            print(f"  ↻ 压缩后剩 {len(history)} 条")

        reply, tokens = chat_once(history)
        history.append({"role": "assistant", "content": reply})

        print(f"第{i}轮 | 消息数={len(history):2d} | prompt_tokens={tokens:5d} | 问：{question}")
        if i == len(TURNS):
            print(f"       └─ 回答开头：{reply[:80]}...")


if __name__ == "__main__":
    run()
    print("\n观察：")
    print("  1) 触发压缩后，消息数是不是降下来了？")
    print("  2) 最后一轮'第一个问题是什么'，靠着摘要，它答对了吗？")
    print("     （对比滑动窗口版：那个是答错的。摘要压缩应该能记住。）")
