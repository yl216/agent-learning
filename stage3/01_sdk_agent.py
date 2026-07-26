"""
阶段 3 · 用 OpenAI Agents SDK 重写 stage1 的文件 agent
对比一下：同样的功能，框架帮你省掉了多少代码。

运行：python 01_sdk_agent.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Windows 终端默认 GBK，打印中文/emoji 会崩，强制 utf-8
sys.stdout.reconfigure(encoding="utf-8")

# 从 agents 框架导入需要的零件
from agents import (
    Agent, Runner, function_tool,
    AsyncOpenAI, OpenAIChatCompletionsModel, set_tracing_disabled,
)

load_dotenv()

# ---- 配置：让框架连到 DeepSeek 而不是 OpenAI ----
set_tracing_disabled(disabled=True)  # 不用官方OpenAI key时，关掉自带的链路追踪
client = AsyncOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)
model = OpenAIChatCompletionsModel(model="deepseek-v4-flash", openai_client=client)

WORKSPACE = Path(__file__).parent / "workspace"


def safe_path(filename: str) -> Path:
    """路径沙箱（和 stage1 一样，硬护栏照旧写在代码里）。"""
    target = (WORKSPACE / filename).resolve()
    if not str(target).startswith(str(WORKSPACE.resolve())):
        raise ValueError(f"拒绝访问沙箱外路径：{filename}")
    return target


# ============ 关键对比点：工具定义 ============
# 还记得 stage1 里那一大段手写的 TOOLS JSON 说明书吗？
# 现在只需 @function_tool 装饰器 —— 框架自动从"函数名 + 类型注解 + docstring"
# 生成那段 JSON schema。你写的 docstring 就是给模型看的 description！

@function_tool
def list_files() -> str:
    """列出工作区里所有文件的名字。想知道有哪些文件时调用。"""
    files = [p.name for p in WORKSPACE.iterdir() if p.is_file()]
    print(f"  🔧 list_files() -> {files}")
    return "\n".join(files) if files else "（目录为空）"


@function_tool
def read_file(filename: str) -> str:
    """读取指定文件的全部内容。需要根据文件内容回答问题时调用。

    Args:
        filename: 文件名，例如 todo.md
    """
    print(f"  🔧 read_file({filename})")
    path = safe_path(filename)
    if not path.exists():
        return f"文件不存在：{filename}"
    return path.read_text(encoding="utf-8")


@function_tool
def write_file(filename: str, content: str) -> str:
    """把内容写入指定文件（会覆盖同名文件）。用户明确要求保存/写入时才调用。

    Args:
        filename: 要写入的文件名
        content: 要写入的完整内容
    """
    print(f"  🔧 write_file({filename})")
    path = safe_path(filename)
    # 硬护栏依旧：写盘前人工确认。框架换了，安全原则不变。
    if input(f"    ⚠️ 允许写入 {filename}？(y/n) ").strip().lower() != "y":
        return "用户拒绝了写入。"
    path.write_text(content, encoding="utf-8")
    return f"已写入 {filename}"

@function_tool
def search_in_files(keyword: str) -> str:
    """在工作区所有文件里搜索关键词，返回命中的文件和行。"""
    hits = []
    for p in WORKSPACE.iterdir():
        if not p.is_file():
            continue
        file_content = p.read_text(encoding="utf-8")
        for line in file_content.splitlines():
            if keyword in line:
                hits.append(f"{p.name}: {line}")
    return "\n".join(hits) if hits else "没找到"


# ============ 定义 agent：把工具挂上去 ============
# 对比 stage1：没有手写的 while 循环、没有手写的 tool_calls 解析、
# 没有手写的 messages.append —— 那些全被框架接管了。
agent = Agent(
    name="文件助手",
    instructions="你是文件助手，通过工具查看和操作工作区文件，基于真实内容回答，不要编造。",
    model=model,
    tools=[list_files, read_file, write_file, search_in_files],
)


if __name__ == "__main__":
    questions = [
        "工作区里有哪些文件？",
        "请读一下 todo.md 的内容。",
        "请把 meeting.txt 里的 '小明' 改成 '小红'，然后保存。",
        "请搜索所有文件里包含 '小明' 的行。",
    ]
    for q in questions:
        print(f"\n{'='*50}\n你：{q}")
        # Runner.run_sync 内部就是那个 agent 循环 —— 你 stage1 手写的东西，现在一行搞定
        result = Runner.run_sync(agent, q)
        print(f"Agent：{result.final_output}")
