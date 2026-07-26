"""
阶段 2 · 上下文管理实验：看着 token 成本随对话膨胀，再用"滑动窗口"给它封顶

运行：python 03_context_management.py

脚本会跑同一组多轮对话两遍：
  - 版本 A：不做任何裁剪 —— 观察 prompt_tokens 一路上涨
  - 版本 B：滑动窗口裁剪 —— 观察 prompt_tokens 被稳住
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

SYSTEM = {"role": "system", "content": "你是一个知识助手，回答尽量详细充实（这会让历史更快变长，方便观察）。"}

# 一组预设的多轮提问，模拟用户和 agent 持续对话
TURNS = [
    "介绍一下 Python 这门语言的历史。",
    "它和 Java 的主要区别是什么？",
    "给我讲讲 Python 的装饰器。",
    "再讲讲生成器和迭代器。",
    "异步编程 async/await 是怎么回事？",
    "刚才我问的第一个问题是什么？",   # 最后这句用来测试"裁剪后还记不记得开头"
]


def chat_once(messages: list) -> tuple[str, int]:
    """发一次请求，返回 (回复文本, 这次输入用掉的 token 数)。"""
    resp = client.chat.completions.create(model=MODEL, messages=messages)
    reply = resp.choices[0].message.content
    prompt_tokens = resp.usage.prompt_tokens   # ← API 告诉我们这次输入花了多少 token
    return reply, prompt_tokens


# ============ 你要填的：滑动窗口裁剪 ============
def trim(messages: list, keep_recent: int = 4) -> list:
    """
    给对话历史"瘦身"：永远保留 system 消息，另外只保留最近 keep_recent 条消息。

    例：messages = [system, u1, a1, u2, a2, u3, a3]，keep_recent=4
        应返回     [system,             u2, a2, u3, a3]   ← system + 最后4条

    # TODO：实现它
    # 提示：
    #   messages[0]        是 system 消息（要保留）
    #   messages[-keep_recent:]  是最后 keep_recent 条消息
    #   把它们拼成一个新列表返回
    """
    # 你的代码 ↓↓↓
    return [messages[0]] + messages[-keep_recent:]
    # 你的代码 ↑↑↑


def run(use_trim: bool):
    label = "版本 B · 滑动窗口裁剪" if use_trim else "版本 A · 不裁剪"
    print(f"\n{'='*60}\n{label}\n{'='*60}")

    history = [SYSTEM]
    for i, question in enumerate(TURNS, 1):
        history.append({"role": "user", "content": question})

        # 裁剪只影响"发给模型的内容"，不影响我们本地保存的完整 history
        to_send = trim(history) if use_trim else history

        reply, tokens = chat_once(to_send)
        history.append({"role": "assistant", "content": reply})

        print(f"第{i}轮 | 发送消息数={len(to_send):2d} | prompt_tokens={tokens:5d} | 问：{question}")
        if i == len(TURNS):
            print(f"       └─ 模型回答开头：{reply[:60]}...")


if __name__ == "__main__":
    run(use_trim=False)   # 先看问题
    run(use_trim=True)    # 再看疗效
    print("\n观察：")
    print("  1) 版本A的 prompt_tokens 是不是一路上涨？")
    print("  2) 版本B的 prompt_tokens 是不是被稳住了？")
    print("  3) 最后一轮'第一个问题是什么'，版本B还答得出来吗？（裁剪的代价）")
