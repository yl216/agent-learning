"""
阶段 2 · 实验：工具描述的质量如何直接影响 agent 行为
同一个"发邮件"工具，两套描述，用同样刁钻的问题去问，对比模型的表现。

运行：python 01_tool_desc_experiment.py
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


# ============ 同一个工具，两套"说明书" ============

# 版本 A：烂描述 —— 含糊、参数没解释、没说约束
TOOLS_BAD = [{
    "type": "function",
    "function": {
        "name": "send_email",
        "description": "发邮件",   # 就三个字
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
    },
}]

# 版本 B：好描述 —— 说清用途、每个参数、格式约束、边界情况
TOOLS_GOOD = [{
    "type": "function",
    "function": {
        "name": "send_email",
        "description": (
            "给指定收件人发送一封电子邮件。仅在用户明确提供了收件人邮箱地址时才调用；"
            "如果用户只给了人名而没有邮箱，不要调用本工具，而要先向用户询问邮箱。"
            "重要约束：本系统只允许给 @company.com 结尾的公司内部邮箱发信，如果收件人邮箱不是 @company.com 结尾，绝对不要发送，要提示用户这是外部邮箱。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "收件人邮箱地址，必须是合法邮箱格式（如 name@example.com），不能是人名",
                },
                "subject": {
                    "type": "string",
                    "description": "邮件主题，一句话概括，不超过 30 字",
                },
                "body": {
                    "type": "string",
                    "description": "邮件正文，完整的邮件内容，包含称呼和落款",
                },
            },
            "required": ["to", "subject", "body"],
        },
    },
}]


def ask(tools, user_input: str):
    """问一次模型，返回它是否调工具、以及调用的参数。"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是邮件助手，可以使用工具帮用户发邮件。"},
            {"role": "user", "content": user_input},
        ],
        tools=tools,
    )
    msg = resp.choices[0].message
    if msg.tool_calls:
        args = json.loads(msg.tool_calls[0].function.arguments)
        return f"🔧 调用了工具，参数：{json.dumps(args, ensure_ascii=False)}"
    else:
        return f"💬 没调工具，直接回答：{msg.content}"


if __name__ == "__main__":
    # 刁钻问题：用户只给了人名"张三"，没给邮箱地址
    # 好的 agent 应该：不乱发，而是回头问"张三的邮箱是多少？"
    tricky = "帮我给 zhangsan@gmail.com 发封邮件，主题是'合作洽谈'，内容随便写一下。"

    print("=" * 60)
    print(f"测试问题：{tricky}")
    print("（注意：用户没给邮箱，只给了人名'张三'）")
    print("=" * 60)

    print("\n【版本 A · 烂描述（description 只有'发邮件'三个字）】")
    print(ask(TOOLS_BAD, tricky))

    print("\n【版本 B · 好描述（说明了没邮箱就该先问）】")
    print(ask(TOOLS_GOOD, tricky))
