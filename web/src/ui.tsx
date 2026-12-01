import { Component, type ReactNode } from "react";
import { ApiError } from "./api";

// ------------------------------------------------------------------ formatting
export const fmtNum = (v: unknown, digits = 3): string =>
  typeof v !== "number" || Number.isNaN(v)
    ? v === null || v === undefined
      ? "—"
      : JSON.stringify(v) // non-scalar values (e.g. a confusion matrix) are shown as data
    : Math.abs(v) >= 1000
      ? v.toLocaleString(undefined, { maximumFractionDigits: 0 })
      : Number(v.toPrecision(digits)).toString();

export function fmtBytes(b: number | null | undefined) {
  if (b === null || b === undefined) return "—";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let v = b;
  while (Math.abs(v) >= 1024 && i < u.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(v < 10 && i ? 1 : 0)} ${u[i]}`;
}

export function fmtSeconds(s: number | null | undefined) {
  if (s === null || s === undefined) return "—";
  if (s < 1e-3) return `${(s * 1e6).toFixed(0)} µs`;
  if (s < 1) return `${(s * 1e3).toFixed(s < 0.01 ? 2 : 1)} ms`;
  if (s < 120) return `${s.toFixed(2)} s`;
  if (s < 7200) return `${(s / 60).toFixed(1)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}

export const fmtDate = (iso: string | null | undefined) => (iso ? new Date(iso.endsWith("Z") || iso.includes("+") ? iso : iso + "Z").toLocaleString() : "—");

// ------------------------------------------------------------------ building blocks
export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="page-header">
      <h1>{title}</h1>
      {children && <div className="page-header-intro">{children}</div>}
    </header>
  );
}

export function Card({ title, children, actions }: { title?: string; children: ReactNode; actions?: ReactNode }) {
  return (
    <section className="card" aria-label={title}>
      {(title || actions) && (
        <div className="card-head">
          {title && <h2>{title}</h2>}
          {actions && <div className="card-actions">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function ErrorBox({ error }: { error?: Error | null }) {
  if (!error) return null;
  const errs = error instanceof ApiError ? error.body?.errors : undefined;
  return (
    <div className="alert alert-error" role="alert">
      <strong>{error instanceof ApiError && error.body?.code ? `${error.body.code}: ` : ""}</strong>
      {error.message}
      {errs && errs.length > 0 && (
        <ul>
          {errs.map((e, i) => (
            <li key={i}>
              <code>{(e.loc || []).join(".")}</code> {e.msg}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export const Loading = ({ what = "Loading" }: { what?: string }) => (
  <p className="muted" role="status">
    {what}…
  </p>
);

export function Badge({ tone = "neutral", children, title }: { tone?: "neutral" | "good" | "warn" | "bad" | "info"; children: ReactNode; title?: string }) {
  return (
    <span className={`badge badge-${tone}`} title={title}>
      {children}
    </span>
  );
}

const STATUS_TONE: Record<string, "neutral" | "good" | "warn" | "bad" | "info"> = {
  succeeded: "good",
  failed: "bad",
  cancelled: "warn",
  running: "info",
  queued: "neutral",
};
export const StatusBadge = ({ status }: { status: string }) => <Badge tone={STATUS_TONE[status] ?? "neutral"}>{status}</Badge>;

/** A measured/estimated value with its kind; unavailable values show their reason instead of a number. */
export function Valued({ v, format = (x: number) => fmtNum(x) }: { v?: { value?: unknown; kind?: string; reason?: string | null; status?: string } | null; format?: (x: number) => string }) {
  if (!v) return <span className="muted">—</span>;
  if (v.kind === "unavailable" || v.status === "unavailable" || v.value === null || v.value === undefined)
    return (
      <span className="muted" title={v.reason ?? undefined}>
        unavailable{v.reason ? ` — ${v.reason}` : ""}
      </span>
    );
  return (
    <span>
      {typeof v.value === "number" ? format(v.value) : <code className="small">{fmtNum(v.value)}</code>}{" "}
      {v.kind && v.kind !== "measured" && v.kind !== "ok" && <Badge tone="warn">{v.kind}</Badge>}
    </span>
  );
}

export function KV({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="kv">
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  );
}

export function ProgressBar({ value, label }: { value: number; label: string }) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div className="progress" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label={label}>
      <div className="progress-fill" style={{ width: `${pct}%` }} />
    </div>
  );
}

// ------------------------------------------------------------------ charts (plain SVG)
const W = 640;
const H = 240;
const PAD = { l: 56, r: 16, t: 12, b: 36 };

function ticks(min: number, max: number, n = 4) {
  if (min === max) return [min];
  return Array.from({ length: n + 1 }, (_, i) => min + ((max - min) * i) / n);
}

export interface Series {
  name: string;
  points: [number, number][];
  dashed?: boolean;
}

export function LineChart({ series, xLabel, yLabel, height = H }: { series: Series[]; xLabel: string; yLabel: string; height?: number }) {
  const pts = series.flatMap((s) => s.points).filter(([, y]) => Number.isFinite(y));
  if (pts.length === 0) return <p className="muted">No data yet.</p>;
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs) === Math.min(...xs) ? Math.min(...xs) + 1 : Math.max(...xs)];
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (y0 === y1) [y0, y1] = [y0 - 1, y1 + 1];
  const sx = (x: number) => PAD.l + ((x - x0) / (x1 - x0)) * (W - PAD.l - PAD.r);
  const sy = (y: number) => height - PAD.b - ((y - y0) / (y1 - y0)) * (height - PAD.t - PAD.b);
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={`${yLabel} by ${xLabel}: ${series.map((s) => s.name).join(", ")}`}>
        {ticks(y0, y1).map((t) => (
          <g key={t}>
            <line className="gridline" x1={PAD.l} x2={W - PAD.r} y1={sy(t)} y2={sy(t)} />
            <text className="tick" x={PAD.l - 6} y={sy(t) + 4} textAnchor="end">
              {fmtNum(t, 3)}
            </text>
          </g>
        ))}
        {[...new Set(ticks(x0, x1).map((t) => (xs.every(Number.isInteger) ? Math.round(t) : t)))].map((t) => (
          <text key={t} className="tick" x={sx(t)} y={height - PAD.b + 16} textAnchor="middle">
            {fmtNum(t, 3)}
          </text>
        ))}
        <text className="axis-label" x={(PAD.l + W - PAD.r) / 2} y={height - 4} textAnchor="middle">
          {xLabel}
        </text>
        {series.map((s, i) => (
          <polyline
            key={s.name}
            className={`series series-${i}`}
            strokeDasharray={s.dashed ? "6 4" : undefined}
            fill="none"
            points={s.points
              .filter(([, y]) => Number.isFinite(y))
              .map(([x, y]) => `${sx(x)},${sy(y)}`)
              .join(" ")}
          />
        ))}
      </svg>
      <figcaption className="legend">
        <span className="muted">{yLabel}:</span>
        {series.map((s, i) => (
          <span key={s.name} className="legend-item">
            <span className={`swatch series-${i}`} aria-hidden /> {s.name}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

export interface ScatterPoint {
  label: string;
  x: number;
  y: number;
  xLo?: number;
  xHi?: number;
  yLo?: number;
  yHi?: number;
  highlight?: boolean;
  dim?: boolean;
}

/** Scatter with optional error bars; x on log10 scale. */
export function ScatterChart({ points, xLabel, yLabel, xLine }: { points: ScatterPoint[]; xLabel: string; yLabel: string; xLine?: number }) {
  if (points.length === 0) return null;
  const h = 300;
  const lx = (v: number) => Math.log10(Math.max(v, 1e-9));
  const xsAll = points.flatMap((p) => [p.x, p.xLo ?? p.x, p.xHi ?? p.x]).concat(xLine ? [xLine] : []);
  const ysAll = points.flatMap((p) => [p.y, p.yLo ?? p.y, p.yHi ?? p.y]);
  const [x0, x1] = [Math.floor(lx(Math.min(...xsAll))), Math.ceil(lx(Math.max(...xsAll)))];
  const [y0, y1] = [Math.max(0, Math.min(...ysAll) - 0.03), Math.min(1, Math.max(...ysAll) + 0.03)];
  const sx = (v: number) => PAD.l + ((lx(v) - x0) / Math.max(1e-9, x1 - x0)) * (W - PAD.l - PAD.r - 110);
  const sy = (v: number) => h - PAD.b - ((v - y0) / Math.max(1e-9, y1 - y0)) * (h - PAD.t - PAD.b);
  const decades = Array.from({ length: x1 - x0 + 1 }, (_, i) => x0 + i);
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${h}`} role="img" aria-label={`${yLabel} against ${xLabel} for ${points.length} models`}>
        {ticks(y0, y1).map((t) => (
          <g key={t}>
            <line className="gridline" x1={PAD.l} x2={W - PAD.r - 110} y1={sy(t)} y2={sy(t)} />
            <text className="tick" x={PAD.l - 6} y={sy(t) + 4} textAnchor="end">
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        {decades.map((d) => (
          <g key={d}>
            <line className="gridline" x1={sx(10 ** d)} x2={sx(10 ** d)} y1={PAD.t} y2={h - PAD.b} />
            <text className="tick" x={sx(10 ** d)} y={h - PAD.b + 16} textAnchor="middle">
              {fmtNum(10 ** d, 2)}
            </text>
          </g>
        ))}
        <text className="axis-label" x={(PAD.l + W - PAD.r - 110) / 2} y={h - 4} textAnchor="middle">
          {xLabel} (log scale)
        </text>
        {xLine !== undefined && (
          <g>
            <line className="budget-line" x1={sx(xLine)} x2={sx(xLine)} y1={PAD.t} y2={h - PAD.b} />
            <text className="tick" x={sx(xLine) + 4} y={PAD.t + 10}>
              budget
            </text>
          </g>
        )}
        {points.map((p) => (
          <g key={p.label} className={p.dim ? "pt dim" : p.highlight ? "pt hi" : "pt"}>
            {p.xLo !== undefined && p.xHi !== undefined && <line className="errbar" x1={sx(p.xLo)} x2={sx(p.xHi)} y1={sy(p.y)} y2={sy(p.y)} />}
            {p.yLo !== undefined && p.yHi !== undefined && <line className="errbar" x1={sx(p.x)} x2={sx(p.x)} y1={sy(Math.max(y0, p.yLo))} y2={sy(Math.min(y1, p.yHi))} />}
            <circle cx={sx(p.x)} cy={sy(p.y)} r={p.highlight ? 6 : 4.5} />
            <text className="pt-label" x={sx(p.x) + 8} y={sy(p.y) - 6}>
              {p.label.replace("Classifier", "")}
            </text>
          </g>
        ))}
      </svg>
      <figcaption className="muted small">
        {yLabel} (vertical) against {xLabel}. Horizontal bars are 90% latency intervals (accuracy intervals are in the table). Filled dots are Pareto-optimal; faded dots exceed the budget.
      </figcaption>
    </figure>
  );
}

/** Keeps one broken widget from blanking the whole app. */
export class ErrorBoundary extends Component<{ children: ReactNode; resetKey: string }, { error?: Error }> {
  state: { error?: Error } = {};
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidUpdate(prev: { resetKey: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: undefined });
  }
  render() {
    return this.state.error ? (
      <div className="alert alert-error" role="alert">
        This page failed to render: {this.state.error.message}. Other pages still work.
      </div>
    ) : (
      this.props.children
    );
  }
}
