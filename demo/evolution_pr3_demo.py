"""
PR-3 LLM 深度进化演示

场景：
  创建一个 skill → 上报 3 次 failure + observed_issues 的 usage →
  自动触发 LLM 进化 → 检查新版本 manifest 是否新增 pitfalls / verification。

依赖：
  - MongoDB 运行中
  - OPENAI_API_KEY 已配置（否则直接退出）

运行：
    python -m demo.evolution_pr3_demo
"""

from __future__ import annotations

from loguru import logger

from src.config import settings
from src.services.skill_service import SkillService
from src.models.skill import (
    SkillCreate, SkillType, UsageRecordCreate, UsageOutcome,
)


def main():
    if not settings.OPENAI_API_KEY:
        print("需要 OPENAI_API_KEY 才能运行本 demo，退出。")
        return

    service = SkillService()
    service.initialize()
    if not service.mongo.is_connected:
        print("MongoDB 未连接，退出。")
        return

    # 1) 创建 skill（故意给一个较"朴素"的步骤列表，让 LLM 有改进空间）
    skill = service.create_skill(SkillCreate(
        name="API 并发调用（PR-3 demo）",
        description="并发调用第三方 API 拉取数据",
        skill_type=SkillType.RECIPE,
        content="Use aiohttp to fan-out requests and gather results.",
        tags=["api", "concurrency", "pr3-demo"],
        creator_agent_id="demo",
    ))
    print(f"\n[1] 初始 skill: {skill.name}  v{skill.version}  id={skill.skill_id}")

    # 2) 3 次失败 usage，给 observed_issues（不同角度指向同一个问题）
    issues_list = [
        ["Got 429 rate-limit after 50 concurrent requests",
         "No retry-after handling; requests are dropped"],
        ["429 rate-limit hit again at ~60 concurrent",
         "aiohttp.ClientSession shared without semaphore"],
        ["Upstream API returns 429; our code doesn't honor Retry-After header"],
    ]
    verifications_hint = [
        "Assert no 429 in response codes after retries",
        "Check final response count equals input count",
        "Assert every request eventually returned 2xx after backoff",
    ]
    for i, (issues, verif) in enumerate(zip(issues_list, verifications_hint), start=1):
        service.record_skill_usage(UsageRecordCreate(
            skill_id=skill.skill_id,
            agent_id="demo-agent",
            conversation_id=f"conv-pr3-{i}",
            outcome=UsageOutcome.FAILURE,
            task=f"concurrent fetch run #{i}",
            observed_issues=issues,
            suggested_verifications=[verif],
        ))
        print(f"    [{i}/3] usage 上报（failure + observed_issues）")

    # 3) 查看版本链
    versions = service.list_skill_versions(skill.skill_id)
    print(f"\n[2] 版本链（{len(versions)} 个版本）:")
    for v in versions:
        print(f"    - v{v.version}  {v.status.value}  id={v.skill_id}  changelog={v.changelog_summary}")

    # 4) 查看 ACTIVE 版本的 manifest 新增内容
    active = service.evolver.get_active_version(skill.skill_id)
    print(f"\n[3] 当前 ACTIVE = v{active.version}")
    if active.manifest:
        print(f"    pitfalls: {len(active.manifest.pitfalls)}")
        for p in active.manifest.pitfalls:
            print(f"      - {p.title}: {p.description[:80]}")
        print(f"    verifications: {len(active.manifest.verification)}")
        for vc in active.manifest.verification:
            print(f"      - {vc.name}: {vc.description[:80]}")

    # 5) 查看 patch 账本
    patches = service.list_skill_patches(root_skill_id=skill.skill_id)
    print(f"\n[4] SkillPatch 账本（{len(patches)} 条）:")
    for p in patches:
        print(f"    - {p.patch_type.value} v{p.from_version}→v{p.to_version} "
              f"[{p.status}] {p.rationale[:60]}")

    # 6) 渲染
    rendered = service.render_skill_as_markdown(active.skill_id)
    print(f"\n[5] 渲染 SKILL.md:\n{'─'*60}\n{rendered.markdown}\n{'─'*60}")

    service.shutdown()


if __name__ == "__main__":
    main()
