"""
演示脚本 v3 —— 展示三层记忆提取 + 多策略检索

运行：
    1. python -m src.main （启动 FastAPI 服务）
    2. python -m demo.quick_start
"""

import requests

API = "http://localhost:8000/api/v1"


def main():
    print("=" * 70)
    print("SkillMemOS v3 演示 —— 三层记忆提取 + 混合检索")
    print("=" * 70)

    # ====== Part 1: 手动创建 Skills ======
    print("\n📝 Part 1: 手动创建 Skills（建立基础 skill 库）")
    print("-" * 50)

    base_skills = [
        {
            "name": "Python数据分析流程",
            "description": "使用pandas和matplotlib进行数据加载、清洗和可视化的标准流程",
            "skill_type": "prompt_template",
            "content": "1. pd.read_csv加载 2. df.info()概况 3. 处理缺失值 4. matplotlib可视化 5. 输出结论",
            "tags": ["数据分析", "pandas", "可视化"],
            "keywords": ["pandas", "matplotlib", "csv", "数据清洗", "可视化"],
        },
        {
            "name": "RESTful API错误处理",
            "description": "API开发中的异常捕获、错误码设计和结构化日志记录",
            "skill_type": "code_snippet",
            "content": "统一异常中间件 + BusinessError类 + {code,message,details}格式 + 4xx/5xx区分",
            "tags": ["后端", "API", "错误处理"],
            "keywords": ["API", "REST", "异常处理", "HTTP", "错误码"],
        },
        {
            "name": "LLM Prompt优化技巧",
            "description": "大语言模型提示词工程：few-shot、chain-of-thought、格式约束",
            "skill_type": "prompt_template",
            "content": "1.明确角色 2.few-shot示例 3.Chain of Thought 4.指定输出格式 5.设置约束",
            "tags": ["LLM", "prompt engineering"],
            "keywords": ["prompt", "LLM", "few-shot", "chain-of-thought", "GPT"],
        },
        {
            "name": "YOLO目标检测部署",
            "description": "使用YOLO模型进行目标检测的训练和部署流程",
            "skill_type": "tool_strategy",
            "content": "1.数据标注(LabelStudio) 2.YOLO-v8训练 3.模型评估(mAP) 4.ONNX导出 5.推理部署",
            "tags": ["CV", "目标检测", "部署"],
            "keywords": ["YOLO", "目标检测", "LabelStudio", "ONNX", "mAP"],
        },
    ]

    for s in base_skills:
        resp = requests.post(f"{API}/skills", json=s)
        if resp.status_code == 201:
            print(f"  ✅ {s['name']}")
        else:
            print(f"  ❌ {s['name']}: {resp.text[:100]}")

    # ====== Part 2: /ingest 三层提取（v3 核心） ======
    print("\n\n🧠 Part 2: /ingest 三层提取（Episode / Skill / EventLog）")
    print("-" * 50)

    payload = {
        "agent_id": "agent_data_engineer",
        "task": "分析 CSV 销售数据并生成可视化图表",
        "success": True,
        "duration_seconds": 45.2,
        "messages": [
            {"role": "system", "content": "你是一个数据分析助手。我习惯用 Python 3.11 和 pandas。"},
            {"role": "user", "content": "帮我分析 sales_data.csv，找出销售额最高的产品类别，我偏好使用 matplotlib 生成图表"},
            {"role": "assistant", "content": "好的，我将按以下步骤处理：\n1. 加载 CSV\n2. 数据清洗（统一日期格式）\n3. 按类别分组聚合\n4. 生成可视化"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "python_repl",
                        "arguments": "{\"code\": \"import pandas as pd\\ndf = pd.read_csv('sales_data.csv')\\ndf.info()\"}"
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "python_repl",
             "content": "加载成功，共 15000 行，包含 date/category/amount 三列"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "python_repl",
                        "arguments": "{\"code\": \"df['date'] = pd.to_datetime(df['date'], format='mixed')\\ncategory_sales = df.groupby('category')['amount'].sum().sort_values(ascending=False)\"}"
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_2", "name": "python_repl",
             "content": "电子产品: 2.3M, 服装: 1.8M, 家具: 1.2M, 食品: 0.8M"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "python_repl",
                        "arguments": "{\"code\": \"import matplotlib.pyplot as plt\\nplt.bar(category_sales.index, category_sales.values)\\nplt.savefig('sales_by_category.png')\"}"
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_3", "name": "python_repl",
             "content": "图表已保存到 sales_by_category.png"},
            {"role": "assistant", "content": "分析完成。电子产品类别销售额最高（230万元），占总销售额的 35%。"},
        ],
    }

    print(f"  任务: {payload['task']}")
    print(f"  Agent: {payload['agent_id']}")
    print(f"  消息数: {len(payload['messages'])}")

    resp = requests.post(f"{API}/ingest", json=payload)
    if resp.status_code == 200:
        result = resp.json()
        stats = result.get("stats", {})
        print(f"\n  提取统计: {stats}")

        print(f"\n  📖 Episodes ({len(result['episodes'])}):")
        for ep in result["episodes"]:
            print(f"    • {ep['title']}")
            print(f"      摘要: {ep['summary'][:80]}...")
            print(f"      关键动作: {ep['key_actions'][:3]}")

        print(f"\n  🎯 Skills ({len(result['skills'])}):")
        for s in result["skills"]:
            tag = "⚠️ 反模式" if s.get("anti_pattern") else "✅"
            print(f"    {tag} [{s['skill_type']}] {s['name']}")
            print(f"       {s['description'][:70]}...")

        print(f"\n  🧩 EventLog 三元组 ({len(result['events'])}):")
        for ev in result["events"]:
            polarity = "" if ev["polarity"] else " [NOT]"
            print(f"    • ({ev['subject']}, {ev['predicate']}{polarity}, {ev['object']}) "
                  f"conf={ev['confidence']:.2f}")
    else:
        print(f"  ⚠️  ingest 失败（可能需要配置 OPENAI_API_KEY）: {resp.text[:150]}")

    # ====== Part 3: 多策略检索对比 ======
    print("\n\n🔍 Part 3: 多策略检索对比")
    print("-" * 50)

    queries = [
        "如何用YOLO做物体识别",
        "数据处理和画图",
        "怎么写好的AI提示词",
    ]
    methods = ["keyword", "vector", "rrf"]

    for query in queries:
        print(f"\n  查询: \"{query}\"")
        for method in methods:
            resp = requests.post(f"{API}/skills/search", json={
                "query": query,
                "retrieve_method": method,
                "top_k": 3,
            })
            results = resp.json()
            top_names = [r["skill"]["name"] for r in results[:2]]
            print(f"    [{method:8s}] → {', '.join(top_names) if top_names else '无结果'}")

    # ====== Part 4: EventLog 查询（v3 新增） ======
    print("\n\n🧩 Part 4: EventLog 三元组查询")
    print("-" * 50)
    resp = requests.get(f"{API}/events", params={"agent_id": "agent_data_engineer", "limit": 20})
    if resp.status_code == 200:
        events = resp.json()
        print(f"  共 {len(events)} 条事实：")
        for ev in events[:8]:
            print(f"    ({ev['subject']}, {ev['predicate']}, {ev['object']}) "
                  f"conf={ev['confidence']:.2f}")

    # ====== Part 5: 系统统计 ======
    print("\n\n📊 Part 5: 系统统计")
    print("-" * 50)
    resp = requests.get(f"{API}/stats")
    stats = resp.json()
    print(f"  总 Skills: {stats['total_skills']}")
    print(f"  向量索引: {stats['vector_index_size']} 条")
    print(f"  关键词索引: {stats['keyword_index_size']} 条")

    print("\n" + "=" * 70)
    print("v3 关键升级:")
    print("  1. POST /ingest — 三层并行提取（Episode / Skill / EventLog）")
    print("  2. EventLog 三元组 + 受控词表 Predicate 枚举")
    print("  3. MCP Server — python -m src.mcp.server 以 stdio 方式对接 OpenClaw")
    print("  4. 旧 /extract 接口仍然可用（向后兼容）")
    print("=" * 70)


if __name__ == "__main__":
    main()
