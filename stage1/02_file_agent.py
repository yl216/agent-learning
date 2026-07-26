"""
阶段 1 · 1b：文件问答 Agent
在 1a 的循环骨架上，换成 3 个文件工具，并加入两条安全护栏：
  - 路径沙箱：所有文件操作只能在 WORKSPACE 目录内
  - 危险操作确认：写文件前必须人工 y/n 确认

运行：python 02_file_agent.py
然后直接输入问题，比如：
  workspace 里有哪些文件？
  会议纪要里王总要求什么时候交方案？
  把团队名单里北京的人写到 beijing.txt
输入 quit 退出。
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-v4-flash"

# 沙箱根目录：所有文件操作都被限制在这个目录内
WORKSPACE = Path(__file__).parent / "workspace"


# ============ 安全：路径校验 ============
def safe_path(filename: str) -> Path:
    """把文件名解析成绝对路径，并确保它没跑出 WORKSPACE 沙箱。"""
    target = (WORKSPACE / filename).resolve()
    # 如果解析后的路径不在 workspace 底下（比如传了 ../../secret），拒绝
    if not str(target).startswith(str(WORKSPACE.resolve())):
        raise ValueError(f"拒绝访问沙箱外的路径：{filename}")
    return target


# ============ 三个工具的实现 ============
def list_files() -> str:
    files = [p.name for p in WORKSPACE.iterdir() if p.is_file()]
    return "\n".join(files) if files else "（目录为空）"


def read_file(filename: str) -> str:
    path = safe_path(filename)
    if not path.exists():
        return f"文件不存在：{filename}"
    return path.read_text(encoding="utf-8")


def write_file(filename: str, content: str) -> str:
    path = safe_path(filename)
    # 危险操作确认：写盘前停下来问人
    print(f"\n⚠️  Agent 想写入文件：{path}")
    print(f"    内容预览：{content[:100]}{'...' if len(content) > 100 else ''}")
    if input("    允许吗？(y/n) ").strip().lower() != "y":
        return "用户拒绝了写入操作。"
    path.write_text(content, encoding="utf-8")
    return f"已写入 {filename}（{len(content)} 字符）"

def search_in_files(keyword: str) -> str:
    """在工作区所有文件里搜索关键词，返回命中的文件和行。"""
    hits = []
    for p in WORKSPACE.iterdir():
        if not p.is_file():
            continue
          # TODO: 读取这个文件的内容（提示：p.read_text(encoding="utf-8")）
        file_content = p.read_text(encoding="utf-8")
          # TODO: 按行检查，如果某行包含 keyword，就把 "文件名: 那一行" 加进 hits
        for line in file_content.splitlines():
            if keyword in line:
                hits.append(f"{p.name}: {line}")
      # TODO: 如果 hits 为空返回"没找到"，否则把 hits 用换行拼起来返回
    return "\n".join(hits) if hits else "没找到"

# ============ 工具说明书 ============
TOOLS = [
    {"type": "function", "function": {
        "name": "list_files",
        "description": "列出工作区里所有文件的名字。想知道有哪些文件时调用。",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "读取指定文件的全部内容。需要根据文件内容回答问题时调用。",
        "parameters": {
            "type": "object",
            "properties": {"filename": {"type": "string", "description": "文件名，如 todo.md"}},
            "required": ["filename"],
        },
    }},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "把内容写入指定文件（会覆盖同名文件）。用户明确要求保存/写入时才调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "要写入的文件名"},
                "content": {"type": "string", "description": "要写入的完整内容"},
            },
            "required": ["filename", "content"],
        },
    }},
    {"type": "function", "function": {
        "name": "search_in_files",
        "description": "在工作区所有文件里搜索关键词，返回命中的文件和行。需要查找某个信息时调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "要搜索的关键词"},
            },
            "required": ["keyword"],
        },
    }}
]

AVAILABLE_TOOLS = {
    "list_files": list_files,
    "read_file": read_file,
    "write_file": write_file,
    "search_in_files": search_in_files,
}


# ============ Agent 循环（和 1a 几乎一样，注意对比）============
def run_agent(messages: list, max_steps: int = 8) -> str:
    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message

        if not msg.tool_calls:
            messages.append(msg)  # 把最终回答也存进历史，支持多轮对话
            return msg.content

        messages.append(msg)
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            print(f"  🔧 调用 {name}({args})")
            try:
                result = AVAILABLE_TOOLS[name](**args)
            except Exception as e:
                result = f"工具出错：{e}"   # 工具报错也喂回给模型，让它自己想办法
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

    return "达到最大步数仍未完成。"


if __name__ == "__main__":
    print(f"文件问答 Agent 已启动，工作区：{WORKSPACE}")
    print("直接提问，输入 quit 退出。\n")

    # 对话历史在多轮之间保留，所以 agent 能记住上文
    history = [{"role": "system", "content":
        "你是文件助手。通过调用工具来查看和操作工作区里的文件，然后回答用户问题。"
        "回答基于文件真实内容，不要编造。"}]

    while True:
        user_input = input("你：").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        history.append({"role": "user", "content": user_input})
        answer = run_agent(history)
        print(f"\nAgent：{answer}\n")
