"""
PR-1 进化基础设施演示

流程：
1. 创建一个含有结构化 manifest 的初始 skill（v1）
2. Agent 使用若干次并上报 UsageRecord
3. 列出版本链（此时只有 v1）
4. 回滚到 v1（演示回滚机制，会产生 v2=ACTIVE 指回 v1 内容）
5. 渲染 SKILL.md 并打印

使用方法：
    python -m demo.evolution_pr1_demo

依赖：运行中的 MongoDB（否则 evolver 的持久化会跳过）。
"""

from __future__ import annotations

from loguru import logger

from src.services.skill_service import SkillService
from src.models.skill import (
    SkillCreate, SkillType, SkillManifest, Pitfall, VerificationCheck,
    ChangelogEntry, PatchType,
    UsageRecordCreate, UsageOutcome,
)


def make_initial_skill(service: SkillService):
    # 1) 创建一个遗留风格的 skill
    skill = service.create_skill(SkillCreate(
        name="CSV 快速加载与校验",
        description="把 CSV 读入 pandas 并做基础数据校验",
        skill_type=SkillType.CODE_SNIPPET,
        content="步骤：1) read_csv → 2) dtypes 检查 → 3) null 统计",
        tags=["pandas", "data-loading"],
        keywords=["csv", "pandas", "data"],
        creator_agent_id="demo",
    ))

    # 2) 注入一个结构化 manifest（PR-2/PR-3 会自动生成；这里手工构造一个初版）
    manifest = SkillManifest(
        when_to_use="需要快速把本地 CSV 读入内存并做最低限度数据质量校验时",
        steps=[
            "使用 pandas.read_csv 读取文件（指定 encoding=utf-8）",
            "打印 df.dtypes 和 df.shape 做 sanity check",
            "打印 df.isna().sum() 查看缺失值",
        ],
        pitfalls=[
            Pitfall(text="大文件请指定 chunksize 避免 OOM", added_at_version=1),
        ],
        verification=[
            VerificationCheck(
                text="行数与源文件 wc -l 结果一致（±1 为表头）",
                check_type="manual", added_at_version=1,
            ),
        ],
        changelog=[ChangelogEntry(
            from_version=0, to_version=1,
            patch_types=[PatchType.EDIT_METADATA],
            changes=["initial manifest"],
            triggered_by="manual",
        )],
    )
    service.mongo.update_skill(skill.skill_id, {
        "manifest": manifest.model_dump(mode="json"),
    })
    return service.get_skill(skill.skill_id)


def main():
    service = SkillService()
    service.initialize()

    if not service.mongo.is_connected:
        logger.warning("MongoDB 未连接，本 Demo 需要 MongoDB；退出。")
        return

    # --- Step 1: 初始 skill ---
    skill = make_initial_skill(service)
    print(f"\n[1] 创建初始 skill: {skill.name}  skill_id={skill.skill_id}  v{skill.version}")

    # --- Step 2: Agent 使用若干次 ---
    for i, outcome in enumerate([UsageOutcome.SUCCESS, UsageOutcome.FAILURE, UsageOutcome.SUCCESS]):
        usage = service.record_skill_usage(UsageRecordCreate(
            skill_id=skill.skill_id,
            agent_id="demo-agent",
            outcome=outcome,
            task=f"第 {i+1} 次使用",
            observed_issues=["GB18030 编码文件会 UnicodeDecodeError"] if outcome == UsageOutcome.FAILURE else [],
            comment=f"run {i+1}",
        ))
        print(f"[2] 上报 usage: {usage.usage_id[:8]}  outcome={usage.outcome.value}")

    # --- Step 3: 列版本链 ---
    versions = service.list_skill_versions(skill.skill_id)
    print(f"\n[3] 版本链（{len(versions)} 个版本）:")
    for v in versions:
        print(f"    - v{v.version}  {v.status.value}  skill_id={v.skill_id}")

    # --- Step 4: 回滚（由于只有 v1，这里演示 rollback 机制会产出 v2）---
    print("\n[4] 执行 rollback 到 v1（将产生一个 v2 = v1 的副本）")
    new_skill = service.rollback_skill(
        skill_id=skill.skill_id, to_version=1,
        rationale="demo: verify rollback pipeline",
        operator="demo",
    )
    print(f"    → 新版本 v{new_skill.version}  status={new_skill.status.value}")

    # 再查版本链
    versions = service.list_skill_versions(skill.skill_id)
    print("    版本链更新后：")
    for v in versions:
        print(f"    - v{v.version}  {v.status.value}")

    # --- Step 5: 渲染 Markdown ---
    rendered = service.render_skill_as_markdown(new_skill.skill_id)
    print(f"\n[5] 渲染 SKILL.md（v{rendered.version}, scripts={len(rendered.scripts)}）:\n")
    print("─" * 60)
    print(rendered.markdown)
    print("─" * 60)

    service.shutdown()


if __name__ == "__main__":
    main()
