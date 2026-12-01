"""/api/v1/jobs — status, cancellation, event history and live Server-Sent Events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mpa.api.db import Job, JobEvent
from mpa.api.deps import get_scheduler, get_session
from mpa.api.errors import not_found
from mpa.api.scheduler import TERMINAL, Scheduler
from mpa.api.schemas import JobEventOut, JobOut, Page

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("", response_model=Page[JobOut])
def list_jobs(
    session: Annotated[Session, Depends(get_session)],
    status: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Page[JobOut]:
    stmt = select(Job)
    if status:
        stmt = stmt.where(Job.status.in_(status.split(",")))
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = session.scalars(stmt.order_by(Job.created_at.desc()).limit(limit).offset(offset)).all()
    return Page(items=[JobOut.model_validate(j) for j in items], total=total, limit=limit, offset=offset)


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: str, session: Annotated[Session, Depends(get_session)]) -> JobOut:
    j = session.get(Job, job_id)
    if j is None:
        raise not_found("Job", job_id)
    return JobOut.model_validate(j)


@router.post("/{job_id}/cancel", response_model=JobOut)
def cancel_job(
    job_id: str,
    session: Annotated[Session, Depends(get_session)],
    scheduler: Annotated[Scheduler, Depends(get_scheduler)],
) -> JobOut:
    try:
        scheduler.cancel(job_id)
    except KeyError as exc:
        raise not_found("Job", job_id) from exc
    session.expire_all()
    j = session.get(Job, job_id)
    assert j is not None
    return JobOut.model_validate(j)


@router.get("/{job_id}/events", response_model=list[JobEventOut])
def events(
    job_id: str,
    session: Annotated[Session, Depends(get_session)],
    after: int = Query(0, ge=0),
    types: str | None = Query(None, description="Comma-separated event types"),
    limit: int = Query(1000, ge=1, le=10000),
) -> list[JobEventOut]:
    if session.get(Job, job_id) is None:
        raise not_found("Job", job_id)
    stmt = select(JobEvent).where(JobEvent.job_id == job_id, JobEvent.seq > after)
    if types:
        stmt = stmt.where(JobEvent.type.in_(types.split(",")))
    return [JobEventOut.model_validate(e) for e in session.scalars(stmt.order_by(JobEvent.seq).limit(limit))]


@router.get("/{job_id}/stream", summary="Server-Sent Events: job events until the job finishes")
async def stream(job_id: str, request: Request, after: int = Query(0, ge=0)) -> StreamingResponse:
    factory = request.app.state.session_factory
    with factory() as s:
        if s.get(Job, job_id) is None:
            raise not_found("Job", job_id)

    async def gen() -> AsyncIterator[str]:
        last = after
        idle_ticks = 0
        while True:
            if await request.is_disconnected():
                return
            with factory() as s:
                rows = s.scalars(
                    select(JobEvent)
                    .where(JobEvent.job_id == job_id, JobEvent.seq > last)
                    .order_by(JobEvent.seq)
                    .limit(500)
                ).all()
                job = s.get(Job, job_id)
                status = job.status if job else "failed"
                snapshot = JobOut.model_validate(job).model_dump(mode="json") if job else None
            for ev in rows:
                last = ev.seq
                data = json.dumps(
                    {"seq": ev.seq, "ts": ev.ts.isoformat(), "type": ev.type, "payload": ev.payload}
                )
                yield f"id: {ev.seq}\nevent: {ev.type}\ndata: {data}\n\n"
            if rows:
                idle_ticks = 0
                yield f"event: job\ndata: {json.dumps(snapshot)}\n\n"
            if status in TERMINAL and not rows:
                yield f"event: end\ndata: {json.dumps(snapshot)}\n\n"
                return
            idle_ticks += 1
            if idle_ticks % 30 == 0:
                yield ": keep-alive\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
