import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { API, api, del, post, useApi, type Experiment, type Job, type JobEvent, type Page, type Result } from "../api";
import { Card, ErrorBox, fmtBytes, fmtDate, fmtNum, KV, LineChart, Loading, PageHeader, ProgressBar, StatusBadge, Valued } from "../ui";

const TERMINAL = new Set(["succeeded", "failed", "cancelled"]);

export default function JobPage() {
  const { id } = useParams();
  const nav = useNavigate();
  const [job, setJob] = useState<Job>();
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [err, setErr] = useState<Error>();
  const [result, setResult] = useState<Result | null>();
  const seen = useRef(new Set<number>());
  const exp = useApi<Experiment>(job ? `/experiments/${job.experiment_id}` : null);

  useEffect(() => {
    seen.current = new Set();
    setEvents([]);
    setErr(undefined);
    setResult(undefined);
    api<Job>(`/jobs/${id}`).then(setJob, setErr);
    const es = new EventSource(`${API}/jobs/${id}/stream`);
    const onEvent = (m: MessageEvent) => {
      const ev = JSON.parse(m.data) as JobEvent;
      if (seen.current.has(ev.seq)) return; // the stream replays from the start on reconnect
      seen.current.add(ev.seq);
      setEvents((xs) => [...xs, ev]);
    };
    for (const t of ["status", "progress", "epoch", "metric", "resource", "log", "artifact", "result", "error"]) es.addEventListener(t, onEvent);
    es.addEventListener("job", (m) => setJob(JSON.parse((m as MessageEvent).data)));
    es.addEventListener("end", (m) => {
      setJob(JSON.parse((m as MessageEvent).data));
      es.close();
    });
    return () => es.close();
  }, [id]);

  const done = job && TERMINAL.has(job.status);
  useEffect(() => {
    if (done && job?.status === "succeeded")
      api<Page<Result>>(`/results?experiment_id=${job.experiment_id}&limit=500`).then(
        (p) => setResult(p.items.find((r) => r.job_id === job.id) ?? null),
        setErr,
      );
  }, [done, job?.status, job?.experiment_id, job?.id]);

  async function cancel() {
    try {
      setJob(await post<Job>(`/jobs/${id}/cancel`));
    } catch (x) {
      setErr(x as Error);
    }
  }

  async function resume() {
    try {
      const e = await post<Experiment>(`/experiments/${job!.experiment_id}/resume`);
      nav(`/jobs/${e.jobs?.[0]?.id}`);
    } catch (x) {
      setErr(x as Error);
    }
  }

  async function remove() {
    if (!confirm("Delete this experiment with its log and result? Trained model versions are kept. This cannot be undone.")) return;
    try {
      await del(`/experiments/${job!.experiment_id}`);
      nav("/");
    } catch (x) {
      setErr(x as Error);
    }
  }

  if (err && !job) return <ErrorBox error={err} />;
  if (!job) return <Loading />;

  const epochs = events.filter((e) => e.type === "epoch").map((e) => e.payload);
  // Tables such as the confusion matrix are shown on the result page.
  const metrics = events.filter((e) => e.type === "metric" && (typeof e.payload.value !== "object" || e.payload.value === null)).map((e) => e.payload);
  const samples = events.filter((e) => e.type === "resource" && e.payload.stage === "sample");
  const feasibility = events.find((e) => e.type === "resource" && e.payload.stage === "feasibility")?.payload;
  const logs = events.filter((e) => e.type === "log");
  const errors = events.filter((e) => e.type === "error");
  const lastProgress = [...events].reverse().find((e) => e.type === "progress")?.payload;
  const lossName = epochs[0]?.loss_name ?? "loss";
  const training = exp.data?.config.training as { checkpoint_every?: number } | undefined;
  const t0 = samples.length ? Date.parse(samples[0].ts) : 0;

  return (
    <>
      <PageHeader title={exp.data?.name ?? "Job"}>
        {exp.data && (
          <>
            {exp.data.kind} · {exp.data.model_name} on {exp.data.dataset_name} · seed {exp.data.seed}
          </>
        )}
      </PageHeader>
      <ErrorBox error={err} />
      <Card
        title="Status"
        actions={
          <>
            {!done && (
              <button className="danger" onClick={cancel} disabled={job.cancel_requested}>
                {job.cancel_requested ? "Cancelling…" : "Cancel job"}
              </button>
            )}
            {done && job.status !== "succeeded" && !!training?.checkpoint_every && (
              <button className="primary" onClick={resume}>
                Resume from last checkpoint
              </button>
            )}
            {done && (
              <button className="danger" onClick={remove}>
                Delete experiment
              </button>
            )}
            {result && (
              <Link className="button primary" to={`/results/${result.id}`}>
                View result
              </Link>
            )}
          </>
        }
      >
        <div aria-live="polite">
          <div className="row" style={{ marginBottom: "0.5rem" }}>
            <StatusBadge status={job.status} />
            <span>{lastProgress ? `${lastProgress.stage}: ${lastProgress.message ?? ""}` : job.message}</span>
          </div>
          <ProgressBar value={job.progress} label="Progress of the current stage" />
        </div>
        <div style={{ marginTop: "0.75rem" }}>
          <KV
            rows={[
              ["Created", fmtDate(job.created_at)],
              ["Started", fmtDate(job.started_at)],
              ["Finished", fmtDate(job.finished_at)],
              ["Exit code", job.exit_code ?? "—"],
              ...(feasibility ? ([["Estimated memory need", `${fmtBytes(feasibility.required_with_margin_bytes)} of ${fmtBytes(feasibility.budget_bytes)} budget`]] as [string, string][]) : []),
            ]}
          />
        </div>
        {job.error_code && (
          <div className="alert alert-error" role="alert">
            <strong>{job.error_code}:</strong> {job.error_message}
          </div>
        )}
        {errors.map((e) => e.payload.traceback && (
          <details key={e.seq}>
            <summary>Traceback</summary>
            <pre>{e.payload.traceback}</pre>
          </details>
        ))}
      </Card>
      <div className="grid grid-2">
        {epochs.length > 0 && (
          <Card title={`Training ${lossName}`}>
            <LineChart
              xLabel="epoch"
              yLabel={lossName}
              series={[
                { name: "train", points: epochs.map((e) => [e.epoch, e.train_loss]) },
                ...(epochs.some((e) => e.val_loss !== undefined && e.val_loss !== null)
                  ? [{ name: "validation", points: epochs.map((e) => [e.epoch, e.val_loss ?? NaN] as [number, number]), dashed: true }]
                  : []),
              ]}
            />
          </Card>
        )}
        {samples.length > 1 && (
          <Card title="Worker memory">
            <LineChart
              xLabel="seconds"
              yLabel="RSS (MB)"
              series={[
                {
                  name: "resident memory",
                  points: samples.map((e) => [(Date.parse(e.ts) - t0) / 1000, e.payload.rss_bytes / 2 ** 20]),
                },
              ]}
            />
          </Card>
        )}
      </div>
      {metrics.length > 0 && (
        <Card title="Metrics">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Value</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((m) => (
                  <tr key={m.name}>
                    <td>{m.name}</td>
                    <td>
                      <Valued v={m} format={(x) => fmtNum(x, 4)} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      <Card title={`Log (${logs.length})`}>
        {logs.length === 0 ? (
          <p className="muted">{done ? "No log lines." : "Waiting for the worker…"}</p>
        ) : (
          <div className="log" tabIndex={0} aria-label="Job log">
            {logs.map((l) => (
              <div key={l.seq} className={`lvl-${l.payload.level}`}>
                {new Date(l.ts + "Z").toLocaleTimeString()} {l.payload.level} {l.payload.message}
              </div>
            ))}
          </div>
        )}
      </Card>
    </>
  );
}
