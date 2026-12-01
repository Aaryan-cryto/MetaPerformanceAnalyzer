import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useApi, type Summary } from "../api";
import { Badge, Card, ErrorBox, fmtBytes, fmtDate, fmtSeconds, Loading, PageHeader } from "../ui";
import { headline } from "./Dashboard";

export default function Results() {
  const { data, error } = useApi<Summary[]>("/results/summaries?limit=1000");
  const [sel, setSel] = useState<string[]>([]);
  const [filter, setFilter] = useState("");
  const nav = useNavigate();
  const rows = useMemo(() => {
    const f = filter.toLowerCase();
    return (data ?? []).filter((r) => !f || [r.experiment, r.model, r.estimator, r.dataset, r.kind].some((x) => x?.toLowerCase().includes(f)));
  }, [data, filter]);
  const toggle = (id: string) => setSel((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));

  return (
    <>
      <PageHeader title="History">
        Every stored result. Select two or more to compare them side by side; differences in hardware or data are flagged there.
      </PageHeader>
      <Card
        title={data ? `${rows.length} of ${data.length} results` : "Results"}
        actions={
          <>
            <input type="search" placeholder="Filter by model, dataset, experiment…" aria-label="Filter results" value={filter} onChange={(e) => setFilter(e.target.value)} />
            <button className="primary" disabled={sel.length < 2 || sel.length > 20} onClick={() => nav(`/compare?ids=${sel.join(",")}`)}>
              Compare {sel.length > 0 ? `(${sel.length})` : ""}
            </button>
          </>
        }
      >
        <ErrorBox error={error} />
        {!data && !error && <Loading />}
        {data && data.length === 0 && (
          <p className="muted">
            No results yet. <Link to="/experiments/new">Run an experiment</Link>.
          </p>
        )}
        {rows.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>
                    <span className="sr-only">Select</span>
                  </th>
                  <th>Experiment</th>
                  <th>Model</th>
                  <th>Dataset</th>
                  <th>Headline metric</th>
                  <th className="num">Train time</th>
                  <th className="num">p50 latency (batch 1)</th>
                  <th className="num">Peak memory</th>
                  <th>Device</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.result_id} className={sel.includes(r.result_id) ? "selected" : undefined}>
                    <td>
                      <input type="checkbox" aria-label={`Select ${r.experiment}`} checked={sel.includes(r.result_id)} onChange={() => toggle(r.result_id)} />
                    </td>
                    <td>
                      <Link to={`/results/${r.result_id}`}>{r.experiment}</Link> <span className="muted small">{r.kind}</span>
                    </td>
                    <td>
                      {r.model} <span className="muted small">{r.estimator}</span>
                    </td>
                    <td>{r.dataset}</td>
                    <td>{headline(r)}</td>
                    <td className="num">{fmtSeconds(r.train_wall_s)}</td>
                    <td className="num">{fmtSeconds(r.latency_p50_batch1_s)}</td>
                    <td className="num">{fmtBytes(r.peak_rss_bytes)}</td>
                    <td>
                      {r.device?.used ?? "—"} {r.device?.fallback_from && <Badge tone="warn">fell back from {r.device.fallback_from}</Badge>}
                    </td>
                    <td className="small">{fmtDate(r.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
