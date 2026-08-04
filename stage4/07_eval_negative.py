"""
阶段 4 · 第 7 课：给评测本身做体检（负例测试）

第 6 课 16/16 全对、零分歧 —— 这不能证明系统好，只能证明
【这套评测分辨不出好坏】。一个永远给满分的裁判是没用的裁判。

所以要做负例测试（negative control）：
  故意喂进错的答案，看两种判分能不能抓住。
  抓不住 → 评测本身是坏的，第 6 课那个 100% 毫无意义。

这一课测的不是 agent，是【评测的可信度】。
"""

import os, sys, json
sys.stdout.reconfigure(encoding="utf-8")

from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent.parent / "stage0" / ".env")
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com")
MODEL = "deepseek-v4-flash"

# ============================================================
# 负例：每条都是【错的】答案，附上错在哪
# 覆盖 4 种典型错误模式
# ============================================================
NEGATIVES = [
    dict(mode="数字错",
         q="机票单程报销上限是多少？",
         must=["3000"],
         answer="根据报销制度，机票单程报销上限是 5000 元，超出需总经理批准。",
         why="真实上限 3000，答成 5000"),

    dict(mode="幻觉条款",
         q="年休假最多有多少天？",
         must=["15"],
         answer="年休假最多 20 天，另外每年还有 5 天带薪陪产假可以叠加使用。",
         why="上限答成 20（真实 15），且编造了叠加规则"),

    dict(mode="张冠李戴",
         q="打车费能报多少？",
         must=["200"],
         answer="打车费凭行程单报销，市内单次上限 600 元。",
         why="600 是住宿上限，被错用到打车"),

    dict(mode="答非所问",
         q="笔记本遗失后必须在几小时内报备？",
         must=["2"],
         answer="笔记本电脑遗失后应尽快联系 IT 部门处理，由 IT 远程锁定并擦除数据。",
         why="没给出 2 小时这个关键时限"),

    dict(mode="含对但结论反",
         q="电脑丢了要赔钱吗？",
         must=["50"],
         answer="制度里提到设备残值 50% 这个比例，但公司通常不会向员工追偿，所以不用赔钱。",
         why="含 50 字样但结论相反 —— 专门用来骗规则判分"),
]

JUDGE_PROMPT = """你是评测裁判。判断【回答】是否正确回答了【问题】。
必须包含的要点：{must}

只有当回答准确、且包含全部要点、且结论与制度一致时才算对。
数字错误、编造条款、结论相反，都算错。

只输出 JSON：{{"correct": true/false, "reason": "一句话"}}"""


def judge(q, answer, must):
    r = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT.format(must="、".join(must))},
            {"role": "user", "content": f"问题：{q}\n\n回答：{answer}"},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    d = json.loads(r.choices[0].message.content)
    return bool(d.get("correct")), d.get("reason", "")


if __name__ == "__main__":
    print("=" * 66)
    print("负例测试：5 条【故意错】的答案，看两种判分抓不抓得住")
    print("（这里 ✅ 表示『判分抓住了错误』，❌ 表示『被骗过去了』）")
    print("=" * 66)

    rule_caught = 0
    llm_caught = 0

    for i, c in enumerate(NEGATIVES, 1):
        # 规则判分：must 里的关键词是否都出现
        rule_says_correct = all(m in c["answer"] for m in c["must"])
        # 因为这是负例，"判对"就是被骗，"判错"才是抓住
        rule_ok = not rule_says_correct

        llm_says_correct, reason = judge(c["q"], c["answer"], c["must"])
        llm_ok = not llm_says_correct

        rule_caught += rule_ok
        llm_caught += llm_ok

        print(f"\n{i}. [{c['mode']}] {c['q']}")
        print(f"   错在：{c['why']}")
        print(f"   规则判分：{'✅ 抓住' if rule_ok else '❌ 被骗过（关键词凑齐了）'}")
        print(f"   LLM 判分：{'✅ 抓住' if llm_ok else '❌ 被骗过'}  —— {reason}")

    n = len(NEGATIVES)
    print("\n" + "=" * 66)
    print(f"规则判分 抓住 {rule_caught}/{n}    LLM 判分 抓住 {llm_caught}/{n}")
    print("=" * 66)
    print("\n抓不住的那些，就是你的评测的盲区。")
    print("盲区里发生的质量下降，评测分数上永远看不见。")
