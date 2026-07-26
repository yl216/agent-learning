"""
阶段 3 · Part 2 · MCP Client 端
一个 agent，【自己一个工具都没有】（tools=[] 都没写）。
它靠"插上" 02_mcp_server.py 这个 MCP server，凭空获得了 list/read/search 三个工具。

这就是 MCP 的核心价值：工具和 agent 彻底解耦。
换成 Claude Desktop / Cursor 去连同一个 server，也能立刻用上这些工具。

运行：python 03_mcp_client.py
"""

import os
import sys
import asyncio
from pathlib import Path
from dotenv import load_dotenv

from agents import (
    Agent, Runner,
    AsyncOpenAI, OpenAIChatCompletionsModel, set_tracing_disabled,
)
from agents.mcp import MCPServerStdio   # ← 连接"用 stdio 启动的本地 MCP server"

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

set_tracing_disabled(disabled=True)
client = AsyncOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)
model = OpenAIChatCompletionsModel(model="deepseek-v4-flash", openai_client=client)


async def main():
    # MCPServerStdio 会像启动子进程一样，帮你把 02_mcp_server.py 跑起来，
    # 然后通过它的 stdin/stdout 通信。command/args 就是"怎么启动那个服务"。
    async with MCPServerStdio(
        name="文件服务",
        params={
            "command": sys.executable,          # 用当前这个 python 解释器
            "args": ["02_mcp_server.py"],       # 去跑 server 脚本
            "cwd": str(Path(__file__).parent),  # 在 stage3 目录下启动
        },
    ) as server:
        # 关键：agent 的 tools 是空的，能力全部来自 mcp_servers！
        agent = Agent(
            name="助手",
            instructions="你是文件助手，用可用的工具查看和搜索工作区文件，基于真实内容回答。",
            model=model,
            mcp_servers=[server],   # ← 插上插座，工具自动到位
        )

        questions = [
            "工作区里有哪些文件？",
            "team.csv 里有哪些人？",
            "搜索所有文件里包含 '北京' 的行。",
        ]
        for q in questions:
            print(f"\n{'='*50}\n你：{q}")
            result = await Runner.run(agent, q)
            print(f"Agent：{result.final_output}")


if __name__ == "__main__":
    asyncio.run(main())
