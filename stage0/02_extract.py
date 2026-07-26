"""
阶段 0 · 第 2 步（最终产出）：结构化信息提取命令行工具
输入一段文本 → 模型返回 JSON → 校验 → 打印

新概念：
  1) JSON 模式    —— 让模型只返回合法 JSON，而不是自由文字
  2) pydantic 校验 —— 定义"我要的数据长什么样"，自动检查模型返回是否合规
  3) try/except   —— 出错不崩溃，优雅处理
  4) 重试 + 退避   —— 失败自动重试，每次多等一会儿

用法：
  python 02_extract.py                 # 用内置示例
  python 02_extract.py "你的文本..."    # 提取你自己的文本
"""

import os
import sys
import json
import time
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

MODEL = "deepseek-v4-flash"


# --- 1) 用 pydantic 定义"我想要的数据结构" ---
#     这相当于一张表格模板，模型返回的数据必须能填进这些格子，否则报错
class Extraction(BaseModel):
    people: list[str]    # 文中出现的所有人名
    dates: list[str]     # 文中出现的所有日期
    sentiment: str       # 整体情绪：positive / negative / neutral


# system prompt 里必须出现 "json" 这个词，DeepSeek 的 JSON 模式才会生效
SYSTEM_PROMPT = """你是信息提取助手。从用户文本中提取以下信息，并以 JSON 返回：
- people: 所有人名（字符串列表，没有则空列表）
- dates: 所有日期（字符串列表，没有则空列表）
- sentiment: 整体情绪，只能是 positive / negative / neutral 之一
只返回 JSON，不要任何多余文字。"""


def extract(text: str, max_retries: int = 3) -> Extraction:
    """把一段文本提取成结构化对象；失败会自动重试。"""
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                # 关键：告诉模型必须返回合法 JSON 对象
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content

            data = json.loads(raw)        # 第一关：字符串 → 字典（格式非法会抛 JSONDecodeError）
            return Extraction(**data)     # 第二关：字典 → 校验对象（缺字段/类型错会抛 ValidationError）

        except (json.JSONDecodeError, ValidationError) as e:
            # 模型输出格式不对 —— 重试往往能解决
            print(f"[第 {attempt} 次] 输出格式不合规，重试中... 原因：{e}")
        except Exception as e:
            # 网络错误、限流、密钥问题等 —— 也重试
            print(f"[第 {attempt} 次] 请求出错，重试中... 原因：{e}")

        if attempt < max_retries:
            wait = 2 ** attempt          # 指数退避：等 2s、4s、8s，避免连续猛敲服务器
            print(f"    等待 {wait} 秒后重试...")
            time.sleep(wait)

    raise RuntimeError(f"重试 {max_retries} 次仍然失败，放弃。")


if __name__ == "__main__":
    # 从命令行读文本；没给就用内置示例
    default_text = "王总对这次发布会很不满意，要求团队周五前重做方案"
    text = sys.argv[1] if len(sys.argv) > 1 else default_text

    print(f"输入文本：{text}\n")
    result = extract(text)

    print("提取结果：")
    # ensure_ascii=False 让中文正常显示，而不是被转义成 \uXXXX
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
