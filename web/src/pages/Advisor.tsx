import { useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, useApi, type Dataset, type Page, type Tradeoff } from "../api";
import { Badge, Card, ErrorBox, fmtNum, fmtSeconds, Loading, PageHeader, ScatterChart } from "../ui";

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

export default function Advisor() {
  const [q, setQ] = useSearchParams();
  const datasets = useApi<Page<Dataset>>("/datasets?limit=500");
  const [dv, setDv] = useState(q.get("dv") ?? "");
  const [out, setOut] = useState<Tradeoff>();
  const [err, setErr] = useState<Error>();
  const [busy, setBusy] = useState(false);
  const [budget, setBudget] = useState<{ lat?: number; mem?: number }>({});
  const hist = useApi<Recommendation>(dv ? `/advisor/recommend?dataset_version_id=${dv}&metric=balanced_accuracy` : null);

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
      setOut(await api<Tradeoff>(`/advisor/tradeoff?${p}`));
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
            <p className="small muted">All values are estimates (prediction and 90% interval); none of these models was trained on your data.</p>
            <ul className="small">
              {out.notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          </Card>
        </>
      )}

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
