import { useEffect, useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, post, useApi, type Checks, type Dataset, type Page, type Tradeoff } from "../api";
import { Badge, Card, ErrorBox, fmtBytes, fmtNum, fmtSeconds, Loading, PageHeader, ScatterChart, StatusBadge } from "../ui";

interface Recommendation {
  status: string;
  message?: string;
  metric: string;
  n_datasets: number;
  min_datasets: number;
  ranking: { model: string; predicted: number }[];
  validation: Record<string, unknown> | null;
}

const band = (b: { pred: number; lo: number; hi: number }, f: (x: number) => string) => (
  <>
    {f(b.pred)}{" "}
    <span className="muted small">
      ({f(b.lo)}–{f(b.hi)})
    </span>
  </>
);
const ms = (x: number) => fmtSeconds(x / 1000);
const mb = (x: number) => `${fmtNum(x, 3)} MB`;

const TARGETS: [string, string, (x: number) => string][] = [
  ["bal_acc", "Balanced accuracy", (x) => fmtNum(x, 3)],
  ["lat1_s", "Latency, batch 1", fmtSeconds],
  ["lat256_row_s", "Per row, batch 256", fmtSeconds],
  ["mem_bytes", "Memory", fmtBytes],
  ["train_s", "Training time", fmtSeconds],
];

/** What was predicted before training, next to what the real run measured. */
function CheckTable({ data }: { data: Checks }) {
  return (
    <Card title="Predicted and measured">
      <p className="small muted">
        Each prediction was stored before its model was trained. About 9 in 10 measurements should fall inside the interval; over all your checks:{" "}
        {TARGETS.map(([t, label]) => `${label.toLowerCase()} ${data.inside_interval[t].inside} of ${data.inside_interval[t].of}`).join(" · ")}.
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              {TARGETS.map(([t, label]) => (
                <th key={t}>{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.checks.map((c) => (
              <tr key={c.experiment_id}>
                <td>
                  <Link to={c.result_id ? `/results/${c.result_id}` : `/jobs/${c.job_id}`}>{c.model}</Link>
                  <div className="small muted">{c.dataset}</div>
                  {c.status !== "succeeded" && <StatusBadge status={c.status} />}
                </td>
                {TARGETS.map(([t, , f]) => {
                  const p = c.predicted[t];
                  const m = c.measured[t];
                  return (
                    <td key={t}>
                      {m === null ? (
                        <span className="muted">—</span>
                      ) : (
                        <>
                          {f(m)} <Badge tone={p.lo <= m && m <= p.hi ? "good" : "warn"}>{p.lo <= m && m <= p.hi ? "inside" : "outside"}</Badge>
                        </>
                      )}
                      <div className="small muted">predicted {band(p, f)}</div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export default function Advisor() {
  const [q, setQ] = useSearchParams();
  const datasets = useApi<Page<Dataset>>("/datasets?limit=500");
  const [dv, setDv] = useState(q.get("dv") ?? "");
  const [out, setOut] = useState<Tradeoff>();
  const [err, setErr] = useState<Error>();
  const [busy, setBusy] = useState(false);
  const [budget, setBudget] = useState<{ lat?: number; mem?: number }>({});
  const hist = useApi<Recommendation>(dv ? `/advisor/recommend?dataset_version_id=${dv}&metric=balanced_accuracy` : null);

  const checks = useApi<Checks>("/advisor/checks");
  const [chosen, setChosen] = useState<string[]>([]);
  const [checkErr, setCheckErr] = useState<Error>();
  const pending = checks.data?.checks.some((c) => c.status === "queued" || c.status === "running");
  useEffect(() => {
    if (!pending) return;
    const id = setInterval(checks.reload, 2000);
    return () => clearInterval(id);
  }, [pending, checks.reload]);

  async function check() {
    setCheckErr(undefined);
    try {
      await post("/advisor/checks", { dataset_version_id: dv, models: chosen });
      setChosen([]);
      checks.reload();
    } catch (x) {
      setCheckErr(x as Error);
    }
  }

  const versions = (datasets.data?.items ?? []).flatMap((d) => (d.versions ?? []).filter((v) => v.target_column).map((v) => ({ d, v })));

  async function run(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    const p = new URLSearchParams({ dataset_version_id: dv, risk: String(f.get("risk")) });
    const lat = String(f.get("lat") ?? "");
    const mem = String(f.get("mem") ?? "");
    if (lat) p.set("latency_budget_ms", lat);
    if (mem) p.set("memory_budget_mb", mem);
    setBudget({ lat: lat ? Number(lat) : undefined, mem: mem ? Number(mem) : undefined });
    setQ({ dv });
    setBusy(true);
    setErr(undefined);
    try {
      const t = await api<Tradeoff>(`/advisor/tradeoff?${p}`);
      setOut(t);
      setChosen(t.candidates.filter((c) => c.fits_budget).slice(0, 3).map((c) => c.model));
    } catch (x) {
      setErr(x as Error);
      setOut(undefined);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader title="Advisor">
        Predicts accuracy, latency, memory and training time for each candidate model on your dataset, <strong>before training any of them</strong>, from
        the dataset's meta-features and measurements taken on this machine. Intervals are 90% split-conformal. Method and validation:{" "}
        <code>docs/problem-statement.md</code> §9–§10.
      </PageHeader>
      <Card title="Predict trade-offs">
        <ErrorBox error={datasets.error} />
        {!datasets.data && <Loading />}
        {datasets.data && versions.length === 0 && (
          <p className="muted">
            Needs a classification dataset with a target column. <Link to="/datasets">Upload one</Link>.
          </p>
        )}
        <form className="stack" onSubmit={run}>
          <div className="fields">
            <label>
              Dataset version
              <select value={dv} onChange={(e) => (setDv(e.target.value), setOut(undefined))} required>
                <option value="" disabled>
                  Choose…
                </option>
                {versions.map(({ d, v }) => (
                  <option key={v.id} value={v.id}>
                    {d.name} v{v.version} ({v.n_rows.toLocaleString()} rows)
                  </option>
                ))}
              </select>
            </label>
            <label>
              Latency budget (ms, batch 1)
              <input name="lat" type="number" step="any" min="0" placeholder="no limit" />
            </label>
            <label>
              Memory budget (MB)
              <input name="mem" type="number" step="any" min="0" placeholder="no limit" />
              <span className="hint">Includes the loaded dataset.</span>
            </label>
            <label>
              Tolerated chance of exceeding a budget
              <select name="risk" defaultValue="0.1">
                <option value="0.1">10% (pre-registered default)</option>
                <option value="0.05">5%</option>
                <option value="0.02">2%</option>
              </select>
            </label>
          </div>
          <div>
            <button className="primary" disabled={!dv || busy}>
              {busy ? "Predicting (the first request fits the predictor, about 10 s)…" : "Predict"}
            </button>
          </div>
        </form>
        <ErrorBox error={err} />
      </Card>

      {out && (
        <>
          {out.low_power_mode && (
            <div className="alert alert-warn">
              This computer is in low power mode, so models will run slower than predicted here. Turn it off before you check predictions.
            </div>
          )}
          <Card title="Recommendation">
            {out.pick ? (
              <div className="alert alert-good pick">
                <strong>{out.pick}</strong>: the highest predicted accuracy among models whose latency and memory, with a safety margin, fit
                the budget.
              </div>
            ) : (
              <div className="alert alert-warn">
                No candidate fits the budget with the requested confidence, so nothing is recommended. Loosen a budget or accept a higher
                chance of exceeding it.
              </div>
            )}
            <p className="small muted">
              Device: {out.device} · trained on {out.measurements.rows} measured runs over {out.measurements.datasets} datasets · safety
              margin λ = {out.margin_lambda} of the interval half-width.
            </p>
            <ScatterChart
              xLabel="predicted latency, batch 1 (ms)"
              yLabel="predicted balanced accuracy"
              xLine={budget.lat}
              points={out.candidates.map((c) => ({
                label: c.model,
                x: c.latency_batch1_ms.pred,
                xLo: c.latency_batch1_ms.lo,
                xHi: c.latency_batch1_ms.hi,
                y: c.balanced_accuracy.pred,
                highlight: c.pareto,
                dim: !c.fits_budget,
              }))}
            />
          </Card>
          <Card title="All candidates">
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>
                      <span className="sr-only">Select</span>
                    </th>
                    <th>Model</th>
                    <th>Balanced accuracy</th>
                    <th>Latency, batch 1</th>
                    <th>Per row, batch 256</th>
                    <th>Memory</th>
                    <th>Training time</th>
                    <th>Budget</th>
                  </tr>
                </thead>
                <tbody>
                  {out.candidates.map((c) => (
                    <tr key={c.model} className={c.model === out.pick ? "selected" : undefined}>
                      <td>
                        <input
                          type="checkbox"
                          aria-label={`Select ${c.model}`}
                          checked={chosen.includes(c.model)}
                          onChange={(e) => setChosen(e.target.checked ? [...chosen, c.model] : chosen.filter((m) => m !== c.model))}
                        />
                      </td>
                      <td>
                        {c.model} {c.pareto && <Badge tone="info">Pareto</Badge>}
                      </td>
                      <td>{band(c.balanced_accuracy, (x) => fmtNum(x, 3))}</td>
                      <td>{band(c.latency_batch1_ms, ms)}</td>
                      <td>{band(c.latency_batch256_per_row_ms, ms)}</td>
                      <td>{band(c.memory_mb, mb)}</td>
                      <td>{band(c.train_s, fmtSeconds)}</td>
                      <td>
                        {c.fits_budget ? <Badge tone="good">fits</Badge> : <Badge tone="bad">over</Badge>}
                        <div className="small muted" title="Prediction plus safety margin, the value checked against the budget">
                          {ms(c.latency_with_margin_ms)} · {mb(c.memory_with_margin_mb)}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="row" style={{ margin: "0.75rem 0" }}>
              <button className="primary" disabled={chosen.length === 0} onClick={check}>
                Train {chosen.length || ""} selected and check
              </button>
              <span className="small muted">
                Trains them with default settings, one at a time and with nothing else running, the way the predictor's own data was measured.
              </span>
            </div>
            <ErrorBox error={checkErr} />
            <p className="small muted">All values are estimates (prediction and 90% interval); none of these models was trained on your data.</p>
            <ul className="small">
              {out.notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          </Card>
        </>
      )}

      <ErrorBox error={checks.error} />
      {checks.data && checks.data.checks.length > 0 && <CheckTable data={checks.data} />}

      {dv && (
        <Card title="From your experiment history">
          <ErrorBox error={hist.error} />
          {hist.data?.status === "insufficient_data" && <p className="muted">{hist.data.message}</p>}
          {hist.data && hist.data.ranking.length > 0 && (
            <>
              <p className="small muted">
                A second, separate advisor learned from your own stored results ({hist.data.n_datasets} datasets), ranking models by predicted{" "}
                {hist.data.metric}.
              </p>
              <ol>
                {hist.data.ranking.map((r) => (
                  <li key={r.model}>
                    {r.model}: {fmtNum(r.predicted, 3)}
                  </li>
                ))}
              </ol>
            </>
          )}
        </Card>
      )}
    </>
  );
}
