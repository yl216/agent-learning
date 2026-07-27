"""
阶段 3 · Part 3 补充：A/B 多轮试验
单次运行有随机性，跑 N 轮统计「触发率」和「完成率」才算数据。

判定标准：
  触发 = 调用了 load_skill
  完成 = 最终写出了 周报.md
"""

import sys, io, importlib.util
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

spec = importlib.util.spec_from_file_location("skill_agent", Path(__file__).parent / "04_skill_agent.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

from agents import Runner

Q = "帮我整理一下这周的工作进展，做个周会材料。"
DISTRACTORS = ["daily-report", "monthly-report", "report-archive", "perf-review"]
N = 5


def trial(skill_dirs):
    """跑一轮，返回 (是否触发skill, 是否写出周报)。"""
    out = Path(m.WORKSPACE / "周报.md")
    out.unlink(missing_ok=True)

    agent = m.build_agent(skill_dirs)
    buf = io.StringIO()
    real = sys.stdout
    sys.stdout = buf                      # 吞掉工具打印，只留统计
    try:
        Runner.run_sync(agent, Q)
    except Exception as e:
        sys.stdout = real
        return (False, False)
    sys.stdout = real

    log = buf.getvalue()
    return ("load_skill(" in log, out.exists())


for label, dirs in [
    ("A 组 · 好 description", ["weekly-report"] + DISTRACTORS),
    ("B 组 · 烂 description", ["weekly-report-bad"] + DISTRACTORS),
]:
    fired = done = 0
    marks = []
    for i in range(N):
        f, d = trial(dirs)
        fired += f
        done += d
        marks.append(("✅" if d else ("⚠️" if f else "❌")))
    print(f"{label}：触发 {fired}/{N}，完成 {done}/{N}   {' '.join(marks)}")

print("\n✅=触发且完成   ⚠️=触发但没走完   ❌=没触发")
