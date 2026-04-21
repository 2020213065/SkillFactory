"""
PR-2 脚本固化演示

场景：
  创建一个 skill，让同一个 agent 连续 3 次报告"写了一段相同/相似的 Python 脚本"。
  第 3 次 record 之后，自动固化机制会把脚本加进 skill 的 manifest.scripts，
  同时派生出 v2。

运行：
    python -m demo.evolution_pr2_demo
依赖：运行中的 MongoDB。
"""

from __future__ import annotations

from loguru import logger

from src.services.skill_service import SkillService
from src.models.skill import (
    SkillCreate, SkillType, UsageRecordCreate, UsageOutcome,
)


SCRIPT_V1 = """
import pandas as pd

def load_and_check(path):
    # Load csv and print basic stats
    df = pd.read_csv(path, encoding='utf-8')
    print(df.dtypes)
    print(df.shape)
    print(df.isna().sum())
    return df
""".strip()

# 第二次写：改了变量名 + 改了字符串字面量，但语义相同
SCRIPT_V2 = """
import pandas as pd

def load_dataset(filepath):
    # Read csv file and show stats
    data = pd.read_csv(filepath, encoding='utf-8')
    print(data.dtypes)
    print(data.shape)
    print(data.isna().sum())
    return data
""".strip()

# 第三次写：加了注释、改了函数名，仍是同一语义
SCRIPT_V3 = """
import pandas as pd

# helper for loading and sanity checking csv
def quick_load(csv_file):
    frame = pd.read_csv(csv_file, encoding='utf-8')
    print(frame.dtypes)
    print(frame.shape)
    print(frame.isna().sum())
    return frame
""".strip()


def main():
    service = SkillService()
    service.initialize()
    if not service.mongo.is_connected:
        logger.warning("需要 MongoDB，退出")
        return

    # 1) 创建 skill
    skill = service.create_skill(SkillCreate(
        name="CSV 加载与校验（PR-2 demo）",
        description="演示脚本自动固化",
        skill_type=SkillType.CODE_SNIPPET,
        content="read_csv + sanity check",
        tags=["pandas", "pr2-demo"],
        creator_agent_id="demo",
    ))
    print(f"\n[1] 初始 skill: {skill.name}  v{skill.version}  id={skill.skill_id}")

    # 2) 连续 3 次上报，相同语义的脚本
    for i, code in enumerate([SCRIPT_V1, SCRIPT_V2, SCRIPT_V3], start=1):
        service.record_skill_usage(UsageRecordCreate(
            skill_id=skill.skill_id,
            agent_id="demo-agent",
            outcome=UsageOutcome.SUCCESS,
            task=f"load_csv run #{i}",
            scripts_written=[{
                "filename": "load_csv.py",
                "language": "python",
                "purpose": "load csv and do sanity check",
                "code": code,
            }],
        ))
        print(f"    [{i}/3] usage 已上报")

    # 3) 查看版本链 —— 期望此时出现 v2
    versions = service.list_skill_versions(skill.skill_id)
    print(f"\n[2] 版本链（{len(versions)} 个版本）:")
    for v in versions:
        print(f"    - v{v.version}  {v.status.value}  id={v.skill_id}  changelog={v.changelog_summary}")

    # 4) 取出当前 ACTIVE 版本并检查 manifest.scripts
    active = service.evolver.freezer._get_active_skill(skill.skill_id)
    print(f"\n[3] 当前 ACTIVE = v{active.version}")
    if active.manifest:
        print(f"    scripts 数量: {len(active.manifest.scripts)}")
        for s in active.manifest.scripts:
            print(f"      - {s.filename} ({s.language}) "
                  f"sig={s.signature_hash}  usage_count={s.usage_count}  since v{s.added_at_version}")

    # 5) 渲染 Markdown
    rendered = service.render_skill_as_markdown(active.skill_id)
    print(f"\n[4] 渲染 SKILL.md:\n{'─'*60}\n{rendered.markdown}{'─'*60}")
    print(f"\n[5] 渲染返回的 scripts 字典 keys = {list(rendered.scripts.keys())}")

    service.shutdown()


if __name__ == "__main__":
    main()
