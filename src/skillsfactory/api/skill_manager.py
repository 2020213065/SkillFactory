"""Skill management routes — real persistence wired in Step 5.

These handlers are now thin adapters:
* translate HTTP input into service calls,
* map domain errors to appropriate status codes.

The persistence & vector logic lives in :mod:`skillsfactory.core.lifecycle`
and :mod:`skillsfactory.core.retrieval`.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, status

from skillsfactory.config import get_settings
from skillsfactory.container import get_container
from skillsfactory.core.lifecycle import (
    OptimisticLockError,
    SkillFuzzyPatchError,
    SkillNotFoundError,
    SkillService,
)
from skillsfactory.core.retrieval import Retriever, RetrieverUnavailable
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import (
    GetSkillsQuery,
    GetSkillsResponse,
    ReportUsageRequest,
    ReportUsageResponse,
    SkillCreateRequest,
    SkillDetail,
    SkillPatchRequest,
    SkillSummary,
)

log = get_logger(__name__)

router = APIRouter(prefix="/v1/skills", tags=["skills"])


# ---------------------------------------------------------------------- helpers


def _validate_category(category: str) -> None:
    cfg = get_settings()
    if category not in {c["id"] for c in cfg.categories}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"unknown category '{category}', "
                f"expected one of {[c['id'] for c in cfg.categories]}"
            ),
        )


def _service() -> SkillService:
    return SkillService(get_container())


def _retriever() -> Retriever:
    return Retriever(get_container())


# ----------------------------------------------------------------------- routes


@router.get(
    "",
    response_model=GetSkillsResponse,
    summary="Retrieve skills for a query (SDK.get_skills entry point).",
)
async def get_skills(
    query: Annotated[str, Query(min_length=2)],
    category: Annotated[str | None, Query()] = None,
    n: Annotated[int, Query(ge=1, le=20)] = 3,
    mode: Annotated[str, Query(pattern=r"^(top_n|best_pick)$")] = "top_n",
) -> GetSkillsResponse:
    if category is not None:
        _validate_category(category)
    q = GetSkillsQuery(query=query, category=category, n=n, mode=mode)
    try:
        return await _retriever().search(q)
    except RetrieverUnavailable as e:
        log.warning("skills.get.unavailable", reason=str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
        ) from e


@router.get(
    "/{skill_id}",
    response_model=SkillDetail,
    summary="Fetch a single skill by id (latest version).",
)
async def get_skill(skill_id: Annotated[str, Path(min_length=1)]) -> SkillDetail:
    try:
        skill = await _service().get_latest(skill_id)
    except SkillNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"skill '{skill_id}' not found",
        ) from e
    return SkillDetail.from_skill(skill)


@router.post(
    "",
    response_model=SkillSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Manually create a skill (used before Creator Agent lands).",
)
async def create_skill(req: SkillCreateRequest) -> SkillSummary:
    _validate_category(req.category)
    skill = await _service().create(req, created_by="manual")
    log.info("skills.create.ok", skill_id=skill.skill_id, name=req.name)
    return SkillSummary.from_skill(skill)


@router.put(
    "/{skill_id}",
    response_model=SkillSummary,
    summary="Replace a skill (full update, new version).",
)
async def update_skill(
    skill_id: Annotated[str, Path(min_length=1)],
    req: SkillCreateRequest,
) -> SkillSummary:
    _validate_category(req.category)
    try:
        skill = await _service().update(skill_id, req, created_by="manual")
    except SkillNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"skill '{skill_id}' not found",
        ) from e
    except OptimisticLockError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(e)
        ) from e
    log.info("skills.update.ok", skill_id=skill_id, version=skill.version)
    return SkillSummary.from_skill(skill)


@router.post(
    "/{skill_id}/patch",
    response_model=SkillSummary,
    summary="Atomic patch via fuzzy find-and-replace (Updater Agent hook).",
)
async def patch_skill(
    skill_id: Annotated[str, Path(min_length=1)],
    req: SkillPatchRequest,
) -> SkillSummary:
    try:
        skill = await _service().patch(skill_id, req, created_by="updater_agent")
    except SkillNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"skill '{skill_id}' not found",
        ) from e
    except OptimisticLockError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(e)
        ) from e
    except SkillFuzzyPatchError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "patch_not_applicable",
                "patch_index": e.patch_index,
                "message": str(e),
            },
        ) from e
    log.info(
        "skills.patch.ok",
        skill_id=skill_id,
        new_version=skill.version,
        patch_count=len(req.patches),
    )
    return SkillSummary.from_skill(skill)


@router.post(
    "/{skill_id}/report_usage",
    response_model=ReportUsageResponse,
    summary="Report success/failure for a skill call (feeds success_rate & constraints).",
)
async def report_usage(
    skill_id: Annotated[str, Path(min_length=1)],
    req: ReportUsageRequest,
) -> ReportUsageResponse:
    if req.skill_id != skill_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="skill_id in path and body must match",
        )
    if not req.success and req.failure_reason_type is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="failure_reason_type is required when success=false",
        )

    # Only carry the external_constraint into constraints[] when the
    # failure is truly an env/permission issue — matches立项书 §3.6.
    external = (
        req.external_constraint
        if (req.external_constraint and req.failure_reason_type == "external_constraint")
        else None
    )
    try:
        new_rate = await _service().record_usage(
            skill_id,
            success=req.success,
            external_constraint=external,
            session_id=req.session_id,
        )
    except SkillNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"skill '{skill_id}' not found",
        ) from e

    # Unused-import guard removed: the old stub measured latency via
    # ``time.perf_counter()``. Persistence is now fast enough that the
    # service logs its own timing.

    log.info(
        "skills.report_usage.ok",
        skill_id=skill_id,
        success=req.success,
        failure_type=req.failure_reason_type,
        new_rate=new_rate,
    )
    return ReportUsageResponse(accepted=True, new_success_rate=new_rate)
