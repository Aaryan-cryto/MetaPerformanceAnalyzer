import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { API, post, useApi, type Experiment, type Result } from "../api";
import { Badge, Card, ErrorBox, fmtBytes, fmtDate, fmtNum, fmtSeconds, KV, LineChart, Loading, PageHeader, Valued } from "../ui";

type V = { value?: number | null; kind?: string; reason?: string | null; status?: string; unit?: string | null };
interface Batch {
  batch_size: number;
  repetitions_completed: number;
  truncated_by_time_budget: boolean;
  latency_s: { p50: number; p95: number; p99: number; mean: number; std: number };
  per_row_latency_s: V;
  throughput_rows_per_s: V;
}

/** Structured metrics get their own tables; as raw JSON they push the number columns off the page. */
function ClassTables({ metrics }: { metrics: Record<string, unknown> }) {
  const cm = (metrics.confusion_matrix as { value?: { labels: string[]; matrix: number[][] } | null })?.value;
  const per = (metrics.per_class as { value?: { label: string; precision: number; recall: number; f1: number; support: number }[] | null })?.value;
  if (!cm && !per) return null;
  return (
    <div className="grid grid-2">
      {cm && (
        <Card title="Confusion matrix (test)">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>True ↓ / predicted →</th>
                  {cm.labels.map((l) => (
                    <th key={l} className="num">
                      {l}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.matrix.map((row, i) => (
                  <tr key={cm.labels[i]}>
                    <th scope="row">{cm.labels[i]}</th>
                    {row.map((n, j) => (
                      <td key={j} className={i === j ? "num best" : "num"}>
                        {n}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      {per && (
        <Card title="Per class (test)">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Class</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1</th>
                  <th className="num">Rows</th>
                </tr>
              </thead>
              <tbody>
                {per.map((c) => (
                  <tr key={c.label}>
                    <th scope="row">{c.label}</th>
                    <td className="num">{fmtNum(c.precision)}</td>
                    <td className="num">{fmtNum(c.recall)}</td>
                    <td className="num">{fmtNum(c.f1)}</td>
                    <td className="num">{c.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

export default function ResultDetail() {
  const { id } = useParams();
  const nav = useNavigate();
  const res = useApi<Result>(`/results/${id}`);
  const exp = useApi<Experiment>(res.data ? `/experiments/${res.data.experiment_id}` : null);
  const [err, setErr] = useState<Error>();
  const [busy, setBusy] = useState(false);

  if (res.error) return <ErrorBox error={res.error} />;
  if (!res.data) return <Loading />;
  const r = res.data;
  const env = r.environment as Record<string, any>;
  const bench = r.benchmark as Record<string, any> | null;
  const history = ((r.training as Record<string, any> | null)?.history ?? []) as { epoch: number; train_loss: number; val_loss?: number | null; loss_name: string }[];
  const predictions = r.data_info.preview as { columns: string[]; rows: unknown[][] } | undefined;
  const scalarMetrics = Object.entries(r.metrics).filter(([, v]) => typeof (v as V).value !== "object" || (v as V).value === null);
  const cv = (r.training as Record<string, any> | null)?.cross_validation as { folds: number; metrics: Record<string, { mean: number; std: number }> } | undefined;
  const device = env.device as { requested?: string; used?: string; verified?: boolean; fallback_from?: string; note?: string } | undefined;

  async function reproduce() {
    setBusy(true);
    setErr(undefined);
    try {
      const e = await post<Experiment>(`/experiments/${r.experiment_id}/reproduce`);
      nav(`/jobs/${e.jobs?.[0]?.id}`);
    } catch (x) {
      setErr(x as Error);
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader title={exp.data?.name ?? "Result"}>
        {exp.data && (
          <>
            {exp.data.kind} · {exp.data.model_name} on {exp.data.dataset_name} · evaluated on {r.evaluated_on ?? "—"} · {fmtDate(r.created_at)}
          </>
        )}
      </PageHeader>
      <div className="row" style={{ marginBottom: "1rem" }}>
        <button className="primary" onClick={reproduce} disabled={busy}>
          {busy ? "Queuing…" : "Reproduce (same seed, config and data)"}
        </button>
        <a className="button" href={`${API}/results/${r.id}/report?format=html`} download={`result-${r.id}.html`}>
          Export HTML
        </a>
        <a className="button" href={`${API}/results/${r.id}/report?format=markdown`} download={`result-${r.id}.md`}>
          Export Markdown
        </a>
        <a className="button" href={`${API}/results/${r.id}/report?format=json`} download={`result-${r.id}.json`}>
          Export JSON
        </a>
        <Link to={`/jobs/${r.job_id}`}>Job log</Link>
      </div>
      <ErrorBox error={err} />
      {r.notes.length > 0 && (
        <div className="alert alert-info">
          <ul>
            {r.notes.map((n, i) => (
              <li key={i}>{String(n)}</li>
            ))}
          </ul>
        </div>
      )}
      {predictions && (
        <Card
          title="Predictions"
          actions={
            <a className="button primary" href={`${API}/results/${r.id}/predictions`} download>
              Download CSV
            </a>
          }
        >
          <div className="table-wrap nowrap">
            <table>
              <thead>
                <tr>
                  {predictions.columns.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {predictions.rows.map((row, i) => (
                  <tr key={i}>
                    {row.map((v, j) => (
                      <td key={j}>{v === null ? <span className="muted">null</span> : typeof v === "number" ? fmtNum(v, 4) : String(v)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small muted">
            First {predictions.rows.length} of {Number(r.data_info.n_rows).toLocaleString()} rows.
          </p>
        </Card>
      )}
      <div className="grid grid-2">
        {!predictions && (
        <Card title="Metrics">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Test</th>
                  {Object.keys(r.train_metrics).length > 0 && <th>Train</th>}
                  {cv && <th title="Mean ± standard deviation over the folds of the training rows">{cv.folds}-fold CV</th>}
                </tr>
              </thead>
              <tbody>
                {scalarMetrics.map(([k, v]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>
                      <Valued v={v as V} format={(x) => fmtNum(x, 4)} />
                    </td>
                    {Object.keys(r.train_metrics).length > 0 && (
                      <td>
                        {typeof r.train_metrics[k] === "number" ? fmtNum(r.train_metrics[k], 4) : <Valued v={r.train_metrics[k] as V} format={(x) => fmtNum(x, 4)} />}
                      </td>
                    )}
                    {cv && <td>{cv.metrics[k] ? `${fmtNum(cv.metrics[k].mean, 4)} ± ${fmtNum(cv.metrics[k].std, 2)}` : "—"}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        )}
        <Card title="Timing and resources">
          <KV
            rows={[
              ...Object.entries(r.timing).map(([k, v]) => [k.replaceAll("_", " "), <Valued key={k} v={v as V} format={(x) => ((v as V).unit === "s" ? fmtSeconds(x) : fmtNum(x))} />] as [string, React.ReactNode]),
              ["Peak memory (RSS)", fmtBytes(r.resources.peak_rss_bytes as number)],
              ["Memory increase during job", fmtBytes(r.resources.peak_rss_delta_bytes as number)],
              [
                "Device",
                <span key="d">
                  {device?.used ?? "—"} {device?.verified ? <Badge tone="good">verified</Badge> : <Badge tone="warn">not verified</Badge>}{" "}
                  {device?.fallback_from && <Badge tone="warn">fell back from {device.fallback_from}</Badge>}
                </span>,
              ],
            ]}
          />
          {device?.note && <p className="small muted">{device.note}</p>}
        </Card>
      </div>
      <ClassTables metrics={r.metrics} />
      {history.length > 0 && (
        <Card title="Training history">
          <LineChart
            xLabel="epoch"
            yLabel={history[0].loss_name}
            series={[
              { name: "train", points: history.map((h) => [h.epoch, h.train_loss]) },
              ...(history.some((h) => h.val_loss != null) ? [{ name: "validation", points: history.map((h) => [h.epoch, h.val_loss ?? NaN] as [number, number]), dashed: true }] : []),
            ]}
          />
        </Card>
      )}
      {bench && (
        <Card title="Inference benchmark">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th className="num">Batch size</th>
                  <th className="num">Runs</th>
                  <th className="num">p50</th>
                  <th className="num">p95</th>
                  <th className="num">p99</th>
                  <th className="num">Per row</th>
                  <th className="num">Throughput (rows/s)</th>
                </tr>
              </thead>
              <tbody>
                {(bench.batches as Batch[]).map((b) => (
                  <tr key={b.batch_size}>
                    <td className="num">{b.batch_size}</td>
                    <td className="num">
                      {b.repetitions_completed} {b.truncated_by_time_budget && <Badge tone="warn">time-limited</Badge>}
                    </td>
                    <td className="num">{fmtSeconds(b.latency_s.p50)}</td>
                    <td className="num">{fmtSeconds(b.latency_s.p95)}</td>
                    <td className="num">{fmtSeconds(b.latency_s.p99)}</td>
                    <td className="num">{fmtSeconds(b.per_row_latency_s.value)}</td>
                    <td className="num">{fmtNum(b.throughput_rows_per_s.value)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <KV
            rows={[
              ["Model size", <Valued key="s" v={bench.model_size_bytes} format={fmtBytes} />],
              ["Load time", <Valued key="l" v={bench.load_time_s} format={fmtSeconds} />],
              ["Parameters", <Valued key="p" v={bench.parameter_count} />],
              ["FLOPs", <Valued key="f" v={bench.flops} />],
              ["GPU utilisation", <Valued key="g" v={bench.gpu_utilisation} />],
              ["Procedure", `${bench.procedure?.warmup} warm-up, timer ${bench.procedure?.timer}${bench.procedure?.includes_preprocessing ? ", includes preprocessing" : ""}`],
            ]}
          />
        </Card>
      )}
      <Card title="Environment (for reproduction)">
        <KV
          rows={[
            ["Hardware", r.hardware_key ?? "—"],
            ["Python", String(env.python?.version ?? env.python ?? "—")],
            ["MPA version", `${env.mpa_version ?? "—"}${env.mpa_git_sha ? ` (${String(env.mpa_git_sha).slice(0, 10)})` : ""}`],
            ["Seed", String(env.seed ?? "—")],
            ["Config hash", <code key="c">{String(env.config_hash ?? "—").slice(0, 16)}</code>],
            ["Dataset fingerprint", <code key="d">{String(env.dataset_fingerprint ?? "—").slice(0, 16)}</code>],
          ]}
        />
        <details style={{ marginTop: "0.75rem" }}>
          <summary>Full environment manifest</summary>
          <pre>{JSON.stringify(env, null, 2)}</pre>
        </details>
        <details>
          <summary>Model details</summary>
          <pre>{JSON.stringify(r.model_info, null, 2)}</pre>
        </details>
      </Card>
    </>
  );
}
