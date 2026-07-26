"""
阶段 3 · Part 2 · MCP Server 端
把文件工具做成一个【独立的服务】，而不是焊死在某个 agent 里。

这个文件本身就是一个能单独启动的程序。任何支持 MCP 的客户端
（Claude Desktop、Cursor、你自己的 SDK agent……）都能连上来用这些工具。

它靠 stdin/stdout 和客户端通信（stdio 传输）——所以：
⚠️ 绝对不要用 print() 往 stdout 打调试信息，那会污染协议！要打就打到 stderr。
"""

import sys
from pathlib import Path
from mcp.server.fastmcp import FastMCP

# 创建一个 MCP server，名字随便起
mcp = FastMCP("文件服务")

WORKSPACE = Path(__file__).parent / "workspace"


def safe_path(filename: str) -> Path:
    """路径沙箱：硬护栏在服务端就守住，客户端是谁都绕不过。"""
    target = (WORKSPACE / filename).resolve()
    if not str(target).startswith(str(WORKSPACE.resolve())):
        raise ValueError(f"拒绝访问沙箱外路径：{filename}")
    return target


# @mcp.tool() 和你熟悉的 @function_tool 几乎一模一样：
# 同样从 docstring + 类型注解 自动生成给模型看的说明书。
# 区别只在于——这些工具现在活在一个独立进程里，通过协议对外提供。

@mcp.tool()
def list_files() -> str:
    """列出工作区里所有文件的名字。"""
    print("[server] list_files 被调用", file=sys.stderr)  # 调试信息打到 stderr
    files = [p.name for p in WORKSPACE.iterdir() if p.is_file()]
    return "\n".join(files) if files else "（目录为空）"


@mcp.tool()
def read_file(filename: str) -> str:
    """读取指定文件的全部内容。

    Args:
        filename: 文件名，例如 todo.md
    """
    print(f"[server] read_file({filename})", file=sys.stderr)
    path = safe_path(filename)
    if not path.exists():
        return f"文件不存在：{filename}"
    return path.read_text(encoding="utf-8")


@mcp.tool()
def search_in_files(keyword: str) -> str:
    """在工作区所有文件里搜索关键词，返回命中的文件和行。

    Args:
        keyword: 要搜索的关键词
    """
    print(f"[server] search_in_files({keyword})", file=sys.stderr)
    hits = []
    for p in WORKSPACE.iterdir():
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if keyword in line:
                hits.append(f"{p.name}: {line}")
    return "\n".join(hits) if hits else "没找到"


if __name__ == "__main__":
    # mcp.run() 默认用 stdio 传输，开始监听客户端请求
    mcp.run()
