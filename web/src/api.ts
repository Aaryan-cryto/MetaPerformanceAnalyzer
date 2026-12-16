// Thin client over /api/v1. Request/response models come from the generated OpenAPI types
// (`npm run gen:api`); endpoints that return free-form JSON get small local interfaces below.
import { useCallback, useEffect, useRef, useState } from "react";
import type { components } from "./schema";

export type Schemas = components["schemas"];
export type Dataset = Schemas["DatasetOut"];
export type DatasetVersion = Schemas["DatasetVersionOut"];
export type DatasetVersionDetail = Schemas["DatasetVersionDetail"];
export type Model = Schemas["ModelOut"];
export type Experiment = Schemas["ExperimentOut"];
export type ExperimentCreate = Schemas["ExperimentCreate"];
export type Job = Schemas["JobOut"];
export type Result = Schemas["ResultOut"];
export type Page<T> = { items: T[]; total: number; limit: number; offset: number };

export interface Capabilities {
  trainable: boolean;
  iterative: boolean;
  fine_tunable: boolean;
  inference: boolean;
  proba: boolean;
  tasks: string[];
  devices: string[];
  save_formats: string[];
  load_formats: string[];
}
export interface CatalogueEntry {
  framework: string;
  key: string;
  display_name: string;
  task: string;
  description: string;
  default_params: Record<string, unknown>;
  capabilities: Capabilities;
}
export interface Framework {
  framework: string;
  display_name: string;
  status: string;
  reason: string | null;
  installed: boolean;
  models: number;
}
export interface MetricInfo {
  name: string;
  tasks: string[];
  higher_is_better: boolean | null;
  description: string;
  scalar: boolean;
  default: boolean;
}
export interface Summary {
  result_id: string;
  experiment_id: string;
  experiment: string;
  kind: string;
  task: string;
  model: string;
  estimator: string;
  dataset: string;
  evaluated_on: string | null;
  metrics: Record<string, number>;
  unavailable_metrics: Record<string, string>;
  train_wall_s: number | null;
  latency_p50_batch1_s: number | null;
  throughput_rows_per_s: number | null;
  throughput_batch_size: number | null;
  model_size_bytes: number | null;
  parameter_count: number | null;
  peak_rss_bytes: number | null;
  hardware_key: string | null;
  device: { requested?: string; used?: string; verified?: boolean; fallback_from?: string } | null;
  seed: number | null;
  created_at: string;
}
export interface JobEvent {
  seq: number;
  ts: string;
  type: string;
  payload: Record<string, any>;
}
export interface Band {
  kind: string;
  pred: number;
  lo: number;
  hi: number;
}
export interface TradeoffCandidate {
  model: string;
  balanced_accuracy: Band;
  latency_batch1_ms: Band;
  latency_batch256_per_row_ms: Band;
  memory_mb: Band;
  train_s: Band;
  latency_with_margin_ms: number;
  memory_with_margin_mb: number;
  fits_budget: boolean;
  pareto: boolean;
}
export interface Tradeoff {
  device: string;
  measurements: { rows: number; datasets: number; status_counts: Record<string, number> };
  low_power_mode: boolean | null;
  interval_coverage: number;
  risk: number;
  margin_lambda: number;
  pick: string | null;
  abstained: boolean;
  candidates: TradeoffCandidate[];
  notes: string[];
}

/** Base units: fractions, seconds and bytes. */
export interface Check {
  experiment_id: string;
  job_id: string;
  result_id: string | null;
  status: string;
  model: string;
  dataset: string;
  predicted: Record<string, { pred: number; lo: number; hi: number }>;
  measured: Record<string, number | null>;
}
export interface Checks {
  checks: Check[];
  inside_interval: Record<string, { inside: number; of: number }>;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public body: { detail?: string; title?: string; code?: string; errors?: { loc?: unknown[]; msg?: string }[] } | null,
  ) {
    super(body?.detail || body?.title || `Request failed (HTTP ${status})`);
  }
}

export const API = "/api/v1";

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const json = init.body !== undefined && !(init.body instanceof FormData);
  const r = await fetch(API + path, {
    ...init,
    headers: json ? { "Content-Type": "application/json", ...init.headers } : init.headers,
  });
  const text = await r.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = { detail: text.slice(0, 300) };
  }
  if (!r.ok) throw new ApiError(r.status, body as ApiError["body"]);
  return body as T;
}

export const post = <T>(path: string, body?: unknown) =>
  api<T>(path, { method: "POST", body: body instanceof FormData ? body : JSON.stringify(body ?? {}) });
export const del = (path: string) => api<null>(path, { method: "DELETE" });

/** GET ``path`` (skipped while null); ``reload`` refetches. */
export function useApi<T>(path: string | null) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<Error>();
  const [loading, setLoading] = useState(false);
  const latest = useRef(0);
  const reload = useCallback(() => {
    const request = ++latest.current; // answers to older requests are dropped, whatever order they arrive in
    if (path === null) return;
    setLoading(true);
    api<T>(path)
      .then(
        (d) => {
          if (request !== latest.current) return;
          setData(d);
          setError(undefined);
        },
        (e) => request === latest.current && setError(e),
      )
      .finally(() => request === latest.current && setLoading(false));
  }, [path]);
  useEffect(reload, [reload]);
  return { data, error, loading, reload };
}
