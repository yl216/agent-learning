"""
阶段 0 · 第 1 步：最简单的一次 API 调用
目标：验证环境能通，理解 SDK 调用的三要素（client → 请求 → 响应）
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# 1) 从 .env 文件把密钥读进环境变量（这样密钥不写死在代码里，更安全）
load_dotenv()

# 2) 创建 client（客户端）。
#    - api_key: 你的密钥
#    - base_url: 请求发到哪 —— 指向 DeepSeek 就用 DeepSeek，指向别家就用别家
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# 3) 发一次对话请求。
#    messages 是一个列表，每条消息有 role（角色）和 content（内容）：
#    - system: 给模型定角色/规则
#    - user:   用户说的话
response = client.chat.completions.create(
    model="deepseek-v4-flash",
    messages=[
        {"role": "system", "content": "你是一个乐于助人的助手，回答简洁。"},
        {"role": "user", "content": "用一句话解释什么是 AI Agent。"},
    ],
)

# 4) 从响应里取出模型说的话。
#    response 结构：choices[0].message.content 就是回复文本
print("模型回复：")
print(response.choices[0].message.content)
