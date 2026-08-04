"""
阶段 4 · Eval 数据集

评测的第一步不是写代码，是【定义什么叫对】。
每条用例标注：问题 + 正确答案应该来自哪个知识块（gold）+ 答案要点（用于判分）。

gold 用 "文件名 / 小节标题" 定位，和 rag_core.chunk_docs() 切出来的块一致。

type 字段用来分析「哪类问题上谁更强」：
  literal  —— 问题措辞和文档字面一致
  synonym  —— 用户说法和文档用词不同（打车 vs 出租车）
  exact    —— 需要精确匹配数字/编号（向量的弱项）
  multi    —— 答案跨多个块
"""

CASES = [
    # ---------- literal：字面对得上 ----------
    dict(type="literal", q="机票单程报销上限是多少？",
         gold=["报销制度 / 交通"], must=["3000"]),
    dict(type="literal", q="一线城市住宿每晚上限多少钱？",
         gold=["报销制度 / 住宿"], must=["600"]),
    dict(type="literal", q="年休假最多有多少天？",
         gold=["考勤与假期 / 二、年休假"], must=["15"]),
    dict(type="literal", q="密码最少要多少位？",
         gold=["IT设备与安全 / 二、账号与权限"], must=["12"]),
    dict(type="literal", q="每月可以申请几天远程办公？",
         gold=["考勤与假期 / 五、远程办公"], must=["4"]),

    # ---------- synonym：用户说法 ≠ 文档用词 ----------
    dict(type="synonym", q="打车费能报多少？",
         gold=["报销制度 / 交通"], must=["200"]),
    dict(type="synonym", q="电脑丢了要赔钱吗？",
         gold=["IT设备与安全 / 四、设备遗失"], must=["50"]),
    dict(type="synonym", q="生病请假需要什么材料？",
         gold=["考勤与假期 / 三、病假"], must=["医院"]),
    dict(type="synonym", q="迟到有什么规定？",
         gold=["考勤与假期 / 一、工作时间"], must=["10:30"]),
    dict(type="synonym", q="我想换个内存大点的机器，行吗？",
         gold=["IT设备与安全 / 一、设备申领"], must=["32G"]),
    dict(type="synonym", q="出差每天吃饭补多少钱？",
         gold=["报销制度 / 餐饮补贴"], must=["120"]),

    # ---------- exact：精确数字/术语，向量的弱项 ----------
    dict(type="exact", q="报销必须在费用发生后多少天内提交？",
         gold=["报销制度 / 三、时限"], must=["30"]),
    dict(type="exact", q="密码每隔多少天必须更换一次？",
         gold=["IT设备与安全 / 二、账号与权限"], must=["90"]),
    dict(type="exact", q="笔记本遗失后必须在几小时内报备？",
         gold=["IT设备与安全 / 四、设备遗失"], must=["2"]),

    # ---------- multi：答案跨多个块 ----------
    dict(type="multi", q="报销机票需要准备哪些凭证，金额上限是多少？",
         gold=["报销制度 / 交通", "报销制度 / 二、凭证要求"], must=["3000", "行程单"]),
    dict(type="multi", q="出差住宿超标了怎么办，需要谁审批？",
         gold=["报销制度 / 住宿"], must=["备注", "部门负责人"]),
]

if __name__ == "__main__":
    import sys, collections
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"用例总数：{len(CASES)}")
    for t, n in collections.Counter(c["type"] for c in CASES).items():
        print(f"  {t:8} {n} 条")
