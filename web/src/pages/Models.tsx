import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { API, api, del, post, useApi, type CatalogueEntry, type Framework, type Model, type Page } from "../api";
import { Badge, Card, ErrorBox, fmtBytes, fmtDate, Loading, PageHeader } from "../ui";

function Caps({ c }: { c?: CatalogueEntry["capabilities"] | null }) {
  if (!c) return <span className="muted">—</span>;
  return (
    <span className="badges">
      {c.iterative && <Badge tone="info">epochs</Badge>}
      {c.proba && <Badge>probabilities</Badge>}
      {c.fine_tunable && <Badge>fine-tunable</Badge>}
      {c.devices.map((d) => (
        <Badge key={d} tone={d === "cpu" ? "neutral" : "good"}>
          {d}
        </Badge>
      ))}
    </span>
  );
}

export default function Models() {
  const frameworks = useApi<Framework[]>("/models/frameworks");
  // The catalogue endpoint is per framework; merge every available one.
  const [catalogue, setCatalogue] = useState<{ data?: CatalogueEntry[]; error?: Error }>({});
  useEffect(() => {
    const avail = (frameworks.data ?? []).filter((f) => f.status === "available");
    if (!avail.length) return;
    Promise.all(avail.map((f) => api<CatalogueEntry[]>(`/models/catalogue?framework=${f.framework}`))).then(
      (lists) => setCatalogue({ data: lists.flat() }),
      (error) => setCatalogue({ error }),
    );
  }, [frameworks.data]);
  const models = useApi<Page<Model>>("/models?limit=500");
  const info = useApi<{ pickle_loading_permitted: boolean; mode: string }>("/system/info");
  const [task, setTask] = useState("classification");
  const [estimator, setEstimator] = useState("");
  const [params, setParams] = useState("{}");
  const [err, setErr] = useState<Error>();
  const [uploadErr, setUploadErr] = useState<Error>();
  const [listErr, setListErr] = useState<Error>();
  const [busy, setBusy] = useState(false);

  const entries = useMemo(() => (catalogue.data ?? []).filter((c) => c.task === task), [catalogue.data, task]);
  const entry = entries.find((c) => c.key === estimator);

  function choose(key: string) {
    setEstimator(key);
    const e = entries.find((c) => c.key === key);
    setParams(JSON.stringify(e?.default_params ?? {}, null, 2));
  }

  async function register(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const f = new FormData(form);
    let parsed: unknown;
    try {
      parsed = JSON.parse(params || "{}");
    } catch {
      setErr(new Error("Parameters must be valid JSON, for example {\"n_estimators\": 200}."));
      return;
    }
    setBusy(true);
    setErr(undefined);
    try {
      await post("/models", {
        name: f.get("name"),
        description: f.get("description") || null,
        framework: entry?.framework,
        estimator,
        task,
        params: parsed,
      });
      form.reset();
      setEstimator("");
      setParams("{}");
      models.reload();
    } catch (x) {
      setErr(x as Error);
    } finally {
      setBusy(false);
    }
  }

  async function upload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const fd = new FormData(form);
    fd.set("trusted", fd.get("trusted") === "on" ? "true" : "false");
    if (!fd.get("description")) fd.delete("description");
    setUploadErr(undefined);
    try {
      await post("/models/upload", fd);
      form.reset();
      models.reload();
    } catch (x) {
      setUploadErr(x as Error);
    }
  }

  async function remove(m: Model) {
    if (!confirm(`Delete model "${m.name}" and its trained versions? This cannot be undone.`)) return;
    setListErr(undefined);
    try {
      await del(`/models/${m.id}`);
      models.reload();
    } catch (x) {
      setListErr(x as Error);
    }
  }

  const available = (frameworks.data ?? []).filter((f) => f.status === "available");

  return (
    <>
      <PageHeader title="Models">
        Register a built-in model with your own parameters (they are validated now, not when training starts), or upload a model you trained
        elsewhere.
      </PageHeader>
      <Card title="Frameworks">
        <ErrorBox error={frameworks.error} />
        {frameworks.data && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Framework</th>
                  <th>Status</th>
                  <th className="num">Models</th>
                  <th>Notes</th>
                </tr>
              </thead>
              <tbody>
                {frameworks.data.map((f) => (
                  <tr key={f.framework}>
                    <td>{f.display_name}</td>
                    <td>
                      <Badge tone={f.status === "available" ? "good" : "neutral"}>{f.status}</Badge>
                    </td>
                    <td className="num">{f.models}</td>
                    <td className="small muted">{f.reason ?? (f.installed ? "installed" : "")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
      <div className="grid grid-2">
        <Card title="Register a built-in model">
          {!catalogue.data && <Loading />}
          <form className="stack" onSubmit={register}>
            <div className="fields">
              <label>
                Task
                <select value={task} onChange={(e) => (setTask(e.target.value), setEstimator(""))}>
                  <option value="classification">classification</option>
                  <option value="regression">regression</option>
                  <option value="clustering">clustering</option>
                </select>
              </label>
              <label>
                Estimator
                <select value={estimator} onChange={(e) => choose(e.target.value)} required>
                  <option value="" disabled>
                    Choose…
                  </option>
                  {entries.map((c) => (
                    <option key={`${c.framework}:${c.key}`} value={c.key}>
                      {c.display_name} ({c.framework})
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Name
                <input name="name" required maxLength={200} />
              </label>
            </div>
            {entry && (
              <p className="small">
                {entry.description} <Caps c={entry.capabilities} />
              </p>
            )}
            <label>
              Parameters (JSON)
              <textarea rows={5} value={params} onChange={(e) => setParams(e.target.value)} spellCheck={false} />
              <span className="hint">Leave as {"{}"} for the defaults. Unknown or invalid values are rejected.</span>
            </label>
            <label>
              Description
              <input name="description" maxLength={5000} />
            </label>
            <ErrorBox error={err} />
            <div>
              <button className="primary" disabled={busy || !estimator}>
                Register model
              </button>
            </div>
          </form>
        </Card>
        <Card title="Upload a trained model">
          <form className="stack" onSubmit={upload}>
            <label>
              Artifact
              <input name="file" type="file" required accept=".skops,.pkl,.joblib,.zip" />
              <span className="hint">
                .skops (scikit-learn, XGBoost, LightGBM) and .zip (PyTorch, as downloaded from this app) are loaded safely. Pickle/joblib can run code when loaded, so they need the trust box
                {info.data && !info.data.pickle_loading_permitted && " and are disabled on this server"}.
              </span>
            </label>
            <div className="fields">
              <label>
                Name
                <input name="name" required maxLength={200} />
              </label>
              <label>
                Task
                <select name="task" defaultValue="classification">
                  <option value="classification">classification</option>
                  <option value="regression">regression</option>
                  <option value="clustering">clustering</option>
                </select>
              </label>
              <label>
                Framework
                <select name="framework" defaultValue="sklearn">
                  {available.map((f) => (
                    <option key={f.framework} value={f.framework}>
                      {f.display_name}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <label>
              Description
              <input name="description" maxLength={5000} />
            </label>
            {info.data?.pickle_loading_permitted && (
              <label className="inline">
                <input name="trusted" type="checkbox" /> I trust this file (allows pickle/joblib)
              </label>
            )}
            <ErrorBox error={uploadErr} />
            <div>
              <button>Upload model</button>
            </div>
          </form>
        </Card>
      </div>
      <Card title={`Registered models${models.data ? ` (${models.data.total})` : ""}`}>
        <ErrorBox error={models.error || listErr} />
        {models.data && models.data.items.length === 0 && <p className="muted">No models yet.</p>}
        {models.data && models.data.items.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Estimator</th>
                  <th>Task</th>
                  <th>Source</th>
                  <th>Trained versions</th>
                  <th>Capabilities</th>
                  <th>Created</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {models.data.items.map((m) => (
                  <tr key={m.id}>
                    <td>
                      {m.name}
                      {Object.keys(m.params).length > 0 && (
                        <div className="small muted">
                          <code>{JSON.stringify(m.params)}</code>
                        </div>
                      )}
                    </td>
                    <td>
                      {m.framework}:{m.estimator}
                    </td>
                    <td>{m.task}</td>
                    <td>{m.source}</td>
                    <td className="small">
                      {m.versions?.length
                        ? m.versions.map((v) => (
                            <div key={v.id}>
                              v{v.version} · {v.format} · {fmtBytes(v.size_bytes)} ·{" "}
                              <a href={`${API}/models/versions/${v.id}/download`} download>
                                download
                              </a>
                              {v.job_id && (
                                <>
                                  {" "}
                                  · <Link to={`/jobs/${v.job_id}`}>job</Link>
                                </>
                              )}
                            </div>
                          ))
                        : "none yet"}
                    </td>
                    <td>
                      <Caps c={m.capabilities as CatalogueEntry["capabilities"] | null} />
                    </td>
                    <td className="small">{fmtDate(m.created_at)}</td>
                    <td>
                      <div className="row">
                        <Link className="button" to={`/experiments/new?model=${m.id}`}>
                          Use
                        </Link>
                        <button className="danger" onClick={() => remove(m)} aria-label={`Delete ${m.name}`}>
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
      <Card title="Built-in catalogue">
        <ErrorBox error={catalogue.error} />
        {catalogue.data && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Task</th>
                  <th>Description</th>
                  <th>Capabilities</th>
                </tr>
              </thead>
              <tbody>
                {catalogue.data.map((c) => (
                  <tr key={`${c.framework}:${c.key}`}>
                    <td>
                      {c.display_name} <span className="muted small">({c.framework})</span>
                    </td>
                    <td>{c.task}</td>
                    <td className="small">{c.description}</td>
                    <td>
                      <Caps c={c.capabilities} />
                    </td>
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
