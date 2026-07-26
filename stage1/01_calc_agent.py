"""
阶段 1 · 1a：最小 Agent —— 只有一个工具（计算器）
目标：看清 agent 循环的完整数据流，理解"模型点名 → 代码执行 → 喂回结果"

运行：python 01_calc_agent.py
"""

import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-v4-flash"


# ============ 第 1 部分：定义工具 ============
# 一个工具 = "真正干活的函数" + "给模型看的说明书"

def calculator(a: float, b: float, op: str) -> float:
    """真正干活的函数：模型不会算数，算数是这里干的。"""
    if op == "add":
        return a + b
    if op == "subtract":
        return a - b
    if op == "multiply":
        return a * b
    if op == "divide":
        return a / b
    raise ValueError(f"未知运算：{op}")


# 说明书：用规范格式告诉模型"有这么个工具、怎么用、参数是什么"。
# 模型完全靠这段描述来决定要不要调、怎么填参数 —— 所以描述要写清楚。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "做两个数的四则运算。需要计算时调用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "第一个数"},
                    "b": {"type": "number", "description": "第二个数"},
                    "op": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"],
                        "description": "运算类型",
                    },
                },
                "required": ["a", "b", "op"],
            },
        },
    }
]

# 一个查找表：把模型说的工具名，映射到真正的 Python 函数
AVAILABLE_TOOLS = {"calculator": calculator}


# ============ 第 2 部分：Agent 循环 ============
def run_agent(user_input: str, max_steps: int = 1):
    # messages 就是"对话历史"，循环中会不断往里追加
    messages = [
        {"role": "system", "content": "你是助手。需要计算时使用提供的工具，不要自己心算。"},
        {"role": "user", "content": user_input},
    ]

    for step in range(1, max_steps + 1):
        print(f"\n--- 第 {step} 步：问模型 ---")

        # ① 把对话历史 + 工具清单发给模型
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        msg = resp.choices[0].message

        # ② 模型没有要调工具 → 说明它给出了最终答案 → 循环结束
        if not msg.tool_calls:
            print("模型给出最终答案，循环结束。")
            return msg.content

        # ③ 模型点名要调工具。先把这条 assistant 消息存进历史（必须存，否则下一轮 API 会报错）
        messages.append(msg)

        # 可能一次点名多个工具，逐个执行
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)  # 参数是 JSON 字符串，要先解析
            print(f"模型想调用：{name}({args})")

            # ④ 真正执行工具 —— 这是你的代码在干活
            result = AVAILABLE_TOOLS[name](**args)
            print(f"工具执行结果：{result}")

            # ⑤ 把结果作为一条 role='tool' 的消息喂回去（要带上 tool_call_id 让模型对上号）
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })
        # 循环回到 ①，模型看到工具结果后决定下一步

    return "达到最大步数仍未完成。"


if __name__ == "__main__":
    # 故意用一个需要两步计算的问题，观察 agent 会循环多轮
    question = "帮我算一下 (12 + 8) 再乘以 3 等于多少？"
    print(f"用户问题：{question}")
    answer = run_agent(question)
    print(f"\n最终答案：{answer}")
