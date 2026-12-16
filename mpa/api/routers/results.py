"""/api/v1/results — results, comparisons (with hardware-difference disclosure) and reports."""

from __future__ import annotations

import html
import json
import re
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from mpa.api.db import DatasetVersion, Experiment, Result
from mpa.api.deps import get_session, get_settings_dep
from mpa.api.errors import ApiError, not_found
from mpa.api.schemas import Page, ResultOut
from mpa.engine.jobs.runner import PREDICTIONS_FILE
from mpa.settings import Settings

router = APIRouter(prefix="/results", tags=["results"])


def _get(session: Session, result_id: str) -> Result:
    r = session.get(Result, result_id)
    if r is None:
        raise not_found("Result", result_id)
    return r


def summarize(r: Result) -> dict[str, Any]:
    exp: Experiment = r.experiment
    dv: DatasetVersion = exp.dataset_version
    scalar = {
        k: v["value"]
        for k, v in r.metrics.items()
        if v.get("status") == "ok" and isinstance(v.get("value"), int | float)
    }
    unavailable = {k: v.get("reason") for k, v in r.metrics.items() if v.get("status") != "ok"}
    bench = r.benchmark or {}
    batches = bench.get("batches") or []
    b1 = next((b for b in batches if b["batch_size"] == 1), None)
    big = max(batches, key=lambda b: b["batch_size"]) if batches else None
    timing = r.timing or {}
    return {
        "result_id": r.id,
        "experiment_id": exp.id,
        "experiment": exp.name,
        "kind": exp.kind,
        "task": exp.task,
        "model": exp.model.name,
        "estimator": exp.model.estimator,
        "dataset": f"{dv.dataset.name} v{dv.version}",
        "dataset_fingerprint": dv.fingerprint,
        "evaluated_on": r.evaluated_on,
        "metrics": scalar,
        "unavailable_metrics": unavailable,
        "train_wall_s": (timing.get("train_wall_s") or {}).get("value"),
        "latency_p50_batch1_s": b1["latency_s"]["p50"] if b1 else None,
        "throughput_rows_per_s": big["throughput_rows_per_s"]["value"] if big else None,
        "throughput_batch_size": big["batch_size"] if big else None,
        "model_size_bytes": (bench.get("model_size_bytes") or {}).get("value"),
        "parameter_count": (bench.get("parameter_count") or {}).get("value"),
        "peak_rss_bytes": (r.resources or {}).get("peak_rss_bytes"),
        "hardware_key": r.hardware_key,
        "hardware": (r.environment or {}).get("hardware"),
        "device": (r.environment or {}).get("device"),
        "low_power_mode": (r.environment or {}).get("low_power_mode"),
        "seed": exp.seed,
        "created_at": r.created_at.isoformat(),
    }


@router.get("", response_model=Page[ResultOut])
def list_results(
    session: Annotated[Session, Depends(get_session)],
    experiment_id: str | None = None,
    model_id: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Page[ResultOut]:
    stmt = select(Result).join(Experiment)
    if experiment_id:
        stmt = stmt.where(Result.experiment_id == experiment_id)
    if model_id:
        stmt = stmt.where(Experiment.model_id == model_id)
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = session.scalars(stmt.order_by(Result.created_at.desc()).limit(limit).offset(offset)).all()
    return Page(items=[ResultOut.model_validate(r) for r in items], total=total, limit=limit, offset=offset)


@router.get("/summaries", summary="Compact rows for tables and charts")
def summaries(
    session: Annotated[Session, Depends(get_session)], limit: int = Query(100, ge=1, le=1000)
) -> list[dict[str, Any]]:
    exp = joinedload(Result.experiment)
    stmt = select(Result).options(
        exp.joinedload(Experiment.model),
        exp.joinedload(Experiment.dataset_version).joinedload(DatasetVersion.dataset),
    )
    rows = session.scalars(stmt.order_by(Result.created_at.desc()).limit(limit)).all()
    return [summarize(r) for r in rows]


@router.get("/compare", summary="Side-by-side comparison; flags hardware/dataset/task differences")
def compare(
    session: Annotated[Session, Depends(get_session)],
    ids: str = Query(..., description="Comma-separated result ids (2-20)"),
) -> dict[str, Any]:
    id_list = [i for i in ids.split(",") if i]
    if not 2 <= len(id_list) <= 20:
        raise ApiError(422, "invalid_request", "Compare needs between 2 and 20 result ids.")
    rows = [summarize(_get(session, i)) for i in id_list]
    warnings: list[str] = []
    if len({r["hardware_key"] for r in rows}) > 1:
        warnings.append(
            "Results were measured on different hardware; timing, latency and memory are not directly "
            "comparable."
        )
    if len({r["low_power_mode"] for r in rows} - {None}) > 1:
        warnings.append("Some results were measured in low power mode, which makes timing values slower.")
    if len({r["dataset_fingerprint"] for r in rows}) > 1:
        warnings.append(
            "Results use different datasets (or dataset versions); quality metrics are not directly "
            "comparable."
        )
    if len({r["task"] for r in rows}) > 1:
        warnings.append("Results are for different tasks.")
    if len({r["evaluated_on"] for r in rows}) > 1:
        warnings.append("Some results were evaluated on different splits.")
    metric_names = sorted({m for r in rows for m in r["metrics"]})
    return {"rows": rows, "metric_names": metric_names, "warnings": warnings}


@router.get("/{result_id}", response_model=ResultOut)
def get_result(result_id: str, session: Annotated[Session, Depends(get_session)]) -> ResultOut:
    return ResultOut.model_validate(_get(session, result_id))


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    return "—" if v is None else str(v)


def markdown_report(r: Result) -> str:
    s = summarize(r)
    env = r.environment or {}
    hw = env.get("hardware", {})
    lines = [
        f"# Experiment report — {s['experiment']}",
        "",
        f"- **Result id:** `{r.id}`  ",
        f"- **Kind / task:** {s['kind']} / {s['task']}  ",
        f"- **Model:** {s['model']} ({s['estimator']})  ",
        f"- **Dataset:** {s['dataset']} (fingerprint `{s['dataset_fingerprint'][:16]}…`)  ",
        f"- **Evaluated on:** {s['evaluated_on'] or 'n/a'} split  ",
        f"- **Seed:** {s['seed']}  ",
        f"- **Hardware:** {hw.get('cpu_model')} · {hw.get('cpu_cores_logical')} cores · "
        f"{(hw.get('ram_total_bytes') or 0) / 2**30:.0f} GiB · {hw.get('os')} {hw.get('os_version')}  ",
        f"- **Device used:** {(env.get('device') or {}).get('used')}  ",
        f"- **mpa:** {env.get('mpa_version')} ({env.get('mpa_git_sha') or 'no git sha'})  ",
        "",
        "## Metrics",
        "",
        "| metric | value | status |",
        "|---|---|---|",
    ]
    for k, v in r.metrics.items():
        if isinstance(v.get("value"), dict | list):
            continue
        lines.append(
            f"| {k} | {_fmt(v.get('value'))} | {v.get('status')}{' — ' + v['reason'] if v.get('reason') else ''} |"
        )
    if r.training:
        t = r.training
        lines += [
            "",
            "## Training",
            "",
            f"- Epochs run: {t.get('epochs_run')}; best epoch: {t.get('best_epoch')}; "
            f"stopped early: {t.get('stopped_early')}",
        ] + [f"- {n}" for n in t.get("notes", [])]
    if r.benchmark:
        lines += [
            "",
            "## Inference benchmark (measured)",
            "",
            "| batch | p50 (ms) | p95 (ms) | rows/s | reps |",
            "|---|---|---|---|---|",
        ]
        for b in r.benchmark.get("batches", []):
            lat = b["latency_s"]
            lines.append(
                f"| {b['batch_size']} | {lat['p50'] * 1e3:.3f} | {lat['p95'] * 1e3:.3f} | "
                f"{_fmt(b['throughput_rows_per_s']['value'])} | {b['repetitions_completed']} |"
            )
        lines.append(
            f"\nModel size: {_fmt(s['model_size_bytes'])} bytes · parameters: {_fmt(s['parameter_count'])}"
        )
    if r.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in r.notes]
    lines += ["", "## Reproduce", "", "```json", json.dumps(env.get("config", {}), indent=2), "```", ""]
    return "\n".join(lines)


@router.get("/{result_id}/predictions", summary="Download the CSV file of a predict job")
def predictions(
    result_id: str,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> FileResponse:
    r = _get(session, result_id)
    path = settings.jobs_dir / r.job_id / PREDICTIONS_FILE
    if not path.is_file():
        raise not_found("Predictions of result", result_id)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", r.experiment.name)
    return FileResponse(path, media_type="text/csv", filename=f"{stem}-predictions.csv")


@router.get("/{result_id}/report", summary="Export a report (json | markdown | html)")
def report(
    result_id: str,
    session: Annotated[Session, Depends(get_session)],
    format: str = Query("markdown", pattern="^(json|markdown|html)$"),
) -> Response:
    r = _get(session, result_id)
    if format == "json":
        payload = {"summary": summarize(r), "result": ResultOut.model_validate(r).model_dump(mode="json")}
        return Response(
            json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="report-{r.id}.json"'},
        )
    md = markdown_report(r)
    if format == "markdown":
        return PlainTextResponse(
            md,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="report-{r.id}.md"'},
        )
    body = (
        "<pre style='white-space:pre-wrap;font:14px/1.5 ui-monospace,monospace'>" + html.escape(md) + "</pre>"
    )
    return HTMLResponse(
        f"<!doctype html><meta charset='utf-8'><title>Report {html.escape(r.id)}</title>{body}"
    )
