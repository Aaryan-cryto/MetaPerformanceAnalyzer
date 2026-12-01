import { Link, useSearchParams } from "react-router-dom";
import { useApi, type MetricInfo, type Summary } from "../api";
import { Card, ErrorBox, fmtBytes, fmtNum, fmtSeconds, Loading, PageHeader } from "../ui";

interface Comparison {
  rows: Summary[];
  metric_names: string[];
  warnings: string[];
}

export default function Compare() {
  const [q] = useSearchParams();
  const ids = q.get("ids") ?? "";
  const { data, error } = useApi<Comparison>(`/results/compare?ids=${encodeURIComponent(ids)}`);
  const registry = useApi<MetricInfo[]>("/metrics");
  const hib = Object.fromEntries((registry.data ?? []).map((m) => [m.name, m.higher_is_better]));

  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;

  const best = (vals: (number | null | undefined)[], higher: boolean | null | undefined) => {
    const xs = vals.filter((v): v is number => typeof v === "number");
    if (xs.length < 2 || higher === null || higher === undefined) return undefined;
    return higher ? Math.max(...xs) : Math.min(...xs);
  };

  // [label, value, format, higher is better (null = no "best")]
  const costRows: [string, (s: Summary) => number | null, (x: number) => string, boolean | null][] = [
    ["Training time", (s) => s.train_wall_s, fmtSeconds, false],
    ["p50 latency, batch 1", (s) => s.latency_p50_batch1_s, fmtSeconds, false],
    ["Throughput (rows/s)", (s) => s.throughput_rows_per_s, (x) => fmtNum(x), true],
    ["Model size", (s) => s.model_size_bytes, fmtBytes, false],
    ["Peak memory", (s) => s.peak_rss_bytes, fmtBytes, false],
    ["Parameters", (s) => s.parameter_count, (x) => fmtNum(x), null],
  ];

  return (
    <>
      <PageHeader title="Compare results">The best value in each row is bold.</PageHeader>
      {data.warnings.map((w) => (
        <div key={w} className="alert alert-warn" role="alert">
          {w}
        </div>
      ))}
      <Card>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th />
                {data.rows.map((r) => (
                  <th key={r.result_id}>
                    <Link to={`/results/${r.result_id}`}>{r.experiment}</Link>
                    <div className="small muted">
                      {r.estimator} · {r.dataset}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.metric_names.map((m) => {
                const b = best(
                  data.rows.map((r) => r.metrics[m]),
                  hib[m],
                );
                return (
                  <tr key={m}>
                    <th scope="row">{m}</th>
                    {data.rows.map((r) => (
                      <td key={r.result_id} className={r.metrics[m] === b ? "best" : undefined}>
                        {m in r.metrics ? fmtNum(r.metrics[m], 4) : <span className="muted">{r.unavailable_metrics[m] ? `unavailable — ${r.unavailable_metrics[m]}` : "—"}</span>}
                      </td>
                    ))}
                  </tr>
                );
              })}
              {costRows.map(([label, get, f, higher]) => {
                const b = best(data.rows.map(get), higher);
                return (
                  <tr key={label}>
                    <th scope="row">{label}</th>
                    {data.rows.map((r) => {
                      const v = get(r);
                      return (
                        <td key={r.result_id} className={v !== null && v === b ? "best" : undefined}>
                          {v === null ? "—" : f(v)}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
              <tr>
                <th scope="row">Device</th>
                {data.rows.map((r) => (
                  <td key={r.result_id}>{r.device?.used ?? "—"}</td>
                ))}
              </tr>
              <tr>
                <th scope="row">Hardware</th>
                {data.rows.map((r) => (
                  <td key={r.result_id} className="small">
                    {r.hardware_key ?? "—"}
                  </td>
                ))}
              </tr>
              <tr>
                <th scope="row">Seed</th>
                {data.rows.map((r) => (
                  <td key={r.result_id}>{r.seed ?? "—"}</td>
                ))}
              </tr>
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
