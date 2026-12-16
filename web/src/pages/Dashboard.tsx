import { Link } from "react-router-dom";
import { useApi, type Summary } from "../api";
import { Card, ErrorBox, fmtBytes, fmtDate, fmtNum, fmtSeconds, Loading, PageHeader, Stat, StatusBadge } from "../ui";

interface DashboardData {
  counts: {
    experiments: number;
    models: number;
    datasets: number;
    results: number;
    completed_evaluations: number;
    training_jobs: number;
    jobs_by_status: Record<string, number>;
  };
  recent_jobs: { id: string; status: string; progress: number; created_at: string; experiment: string; kind: string }[];
  recent_results: Summary[];
}
interface HardwareProfile {
  cpu_model: string;
  cpu_cores_logical: number;
  ram_total_bytes: number;
  os: string;
  os_version: string;
  accelerators: { kind: string; name: string; available: boolean; verified: boolean }[];
}

export const headline = (s: Summary) => {
  if (s.kind === "predict") return "predictions";
  const k = ["balanced_accuracy", "accuracy", "r2", "silhouette"].find((m) => m in s.metrics) ?? Object.keys(s.metrics)[0];
  return k ? `${k} ${fmtNum(s.metrics[k])}` : "no metrics";
};

export default function Dashboard() {
  const { data, error } = useApi<DashboardData>("/system/summary");
  const hw = useApi<HardwareProfile>("/hardware");
  const active = (data?.counts.jobs_by_status.running ?? 0) + (data?.counts.jobs_by_status.queued ?? 0);
  return (
    <>
      <PageHeader title="Dashboard">
        Train, evaluate and benchmark models on your own hardware, and predict the accuracy, latency and memory of candidate models before
        training any of them. Every number below comes from stored runs; nothing is simulated.
      </PageHeader>
      <ErrorBox error={error} />
      {!data && !error && <Loading />}
      {data && (
        <>
          <div className="stats">
            <Stat label="Datasets" value={data.counts.datasets} />
            <Stat label="Models" value={data.counts.models} />
            <Stat label="Experiments" value={data.counts.experiments} />
            <Stat label="Completed evaluations" value={data.counts.completed_evaluations} />
            <Stat label="Active jobs" value={active} hint={active ? "running or queued" : undefined} />
            <Stat label="Failed jobs" value={data.counts.jobs_by_status.failed ?? 0} />
          </div>
          {data.counts.datasets === 0 && (
            <div className="alert alert-info">
              Start by <Link to="/datasets">uploading a dataset</Link>, then <Link to="/models">register a model</Link> and{" "}
              <Link to="/experiments/new">run an experiment</Link>.
            </div>
          )}
          <div className="grid grid-2">
            <Card title="Recent jobs">
              {data.recent_jobs.length === 0 ? (
                <p className="muted">No jobs yet.</p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Experiment</th>
                        <th>Kind</th>
                        <th>Status</th>
                        <th>Created</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.recent_jobs.map((j) => (
                        <tr key={j.id}>
                          <td>
                            <Link to={`/jobs/${j.id}`}>{j.experiment}</Link>
                          </td>
                          <td>{j.kind}</td>
                          <td>
                            <StatusBadge status={j.status} />
                          </td>
                          <td className="small">{fmtDate(j.created_at)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
            <Card title="Recent results">
              {data.recent_results.length === 0 ? (
                <p className="muted">No results yet.</p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Dataset</th>
                        <th>Headline</th>
                        <th className="num">Train</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.recent_results.map((r) => (
                        <tr key={r.result_id}>
                          <td>
                            <Link to={`/results/${r.result_id}`}>{r.model}</Link>
                          </td>
                          <td>{r.dataset}</td>
                          <td>{headline(r)}</td>
                          <td className="num">{fmtSeconds(r.train_wall_s)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
          </div>
        </>
      )}
      <Card title="This machine" actions={<Link to="/hardware">Live monitor</Link>}>
        <ErrorBox error={hw.error} />
        {hw.data ? (
          <p>
            {hw.data.cpu_model}, {hw.data.cpu_cores_logical} cores, {fmtBytes(hw.data.ram_total_bytes)} RAM, {hw.data.os} {hw.data.os_version}.{" "}
            Accelerators:{" "}
            {hw.data.accelerators.length
              ? hw.data.accelerators.map((a) => `${a.name}${a.verified ? " (verified)" : a.available ? " (detected, unverified)" : " (unavailable)"}`).join(", ")
              : "none detected"}
            .
          </p>
        ) : (
          !hw.error && <Loading what="Detecting hardware" />
        )}
      </Card>
    </>
  );
}
