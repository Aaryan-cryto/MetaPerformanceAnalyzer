import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { post, useApi, type Capabilities, type Dataset, type Experiment, type ExperimentCreate, type MetricInfo, type Model, type Page } from "../api";
import { Card, ErrorBox, Loading, PageHeader } from "../ui";

interface HardwareProfile {
  accelerators: { kind: string; available: boolean; verified: boolean; name: string }[];
}

const KIND_HELP: Record<string, string> = {
  train: "Fit a registered built-in model on the training split, then evaluate (and optionally benchmark) it.",
  evaluate: "Score an already trained or uploaded model on the test split without retraining.",
  predict: "Use a trained or uploaded model on a dataset. You get a CSV file with every row and its prediction.",
  benchmark: "Measure inference latency, throughput and memory of a trained or uploaded model.",
};

export default function NewExperiment() {
  const [q] = useSearchParams();
  const nav = useNavigate();
  const models = useApi<Page<Model>>("/models?limit=500");
  const datasets = useApi<Page<Dataset>>("/datasets?limit=500");
  const hw = useApi<HardwareProfile>("/hardware");
  const [kind, setKind] = useState(q.get("kind") ?? "train");
  const [modelId, setModelId] = useState(q.get("model") ?? "");
  const [dvId, setDvId] = useState(q.get("dv") ?? "");
  const model = models.data?.items.find((m) => m.id === modelId);
  const caps = model?.capabilities as Capabilities | undefined;
  const metrics = useApi<MetricInfo[]>(model ? `/metrics?task=${model.task}` : null);
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [bench, setBench] = useState(true);
  const [early, setEarly] = useState(false);
  const [folds, setFolds] = useState(0);
  const [err, setErr] = useState<Error>();
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (metrics.data) setChosen(new Set(metrics.data.filter((m) => m.default).map((m) => m.name)));
  }, [metrics.data]);

  const eligible = useMemo(
    () => (models.data?.items ?? []).filter((m) => (kind === "train" ? m.source === "catalogue" : (m.versions?.length ?? 0) > 0)),
    [models.data, kind],
  );
  useEffect(() => {
    if (models.data && modelId && !eligible.some((m) => m.id === modelId)) setModelId("");
  }, [eligible, modelId, models.data]);

  const versions = (datasets.data?.items ?? []).flatMap((d) => (d.versions ?? []).map((v) => ({ d, v })));
  const dv = versions.find((x) => x.v.id === dvId);

  // Only devices the model supports AND this machine has (the API rejects anything else anyway).
  const present = new Set(["cpu", ...(hw.data?.accelerators ?? []).filter((a) => a.available).map((a) => a.kind)]);
  const devices = (caps?.devices ?? ["cpu"]).filter((d) => present.has(d));
  const needsTarget = kind !== "predict" && model && model.task !== "clustering" && dv && !dv.v.target_column;

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    const num = (k: string) => (f.get(k) === "" || f.get(k) === null ? null : Number(f.get(k)));
    const iterative = !!caps?.iterative && kind === "train";
    const body: ExperimentCreate = {
      name: String(f.get("name")),
      kind: kind as ExperimentCreate["kind"],
      model_id: modelId,
      dataset_version_id: dvId,
      seed: Number(f.get("seed") ?? 42),
      device: f.get("device") as ExperimentCreate["device"],
      metrics: [...chosen],
      split: { test_size: Number(f.get("test_size") ?? 0.2), val_size: Number(f.get("val_size") ?? 0), stratify: f.get("stratify") === "on", shuffle: true },
      training: {
        epochs: iterative ? num("epochs") : null,
        batch_size: iterative ? num("batch_size") : null,
        learning_rate: iterative ? num("learning_rate") : null,
        early_stopping: { enabled: iterative && early, patience: num("patience") ?? 5, min_delta: 0 },
        checkpoint_every: iterative ? (num("checkpoint_every") ?? 0) : 0,
        threads: num("threads"),
      } as ExperimentCreate["training"],
      cv_folds: kind === "train" && model?.task !== "clustering" ? folds : 0,
      benchmark: {
        enabled: kind === "benchmark" || (kind !== "predict" && bench),
        repetitions: num("repetitions") ?? 30,
        warmup: 3,
        batch_sizes: String(f.get("batch_sizes") || "1")
          .split(",")
          .map((s) => Number(s.trim()))
          .filter((n) => n > 0),
      } as ExperimentCreate["benchmark"],
    };
    setBusy(true);
    setErr(undefined);
    try {
      const exp = await post<Experiment>("/experiments", body);
      nav(`/jobs/${exp.jobs?.[0]?.id}`);
    } catch (x) {
      setErr(x as Error);
      setBusy(false);
    }
  }

  if (models.error || datasets.error) return <ErrorBox error={models.error || datasets.error} />;
  if (!models.data || !datasets.data) return <Loading />;

  return (
    <>
      <PageHeader title="New experiment">
        Every experiment runs in its own worker process with a memory limit, and records the environment, seed and data fingerprint so it can
        be reproduced exactly.
      </PageHeader>
      {versions.length === 0 && (
        <div className="alert alert-info">
          You need a dataset first: <Link to="/datasets">upload one</Link>.
        </div>
      )}
      <form className="stack" onSubmit={submit}>
        <Card title="What to run">
          <div className="fields">
            <label>
              Kind
              <select value={kind} onChange={(e) => setKind(e.target.value)}>
                <option value="train">train</option>
                <option value="evaluate">evaluate</option>
                <option value="predict">predict</option>
                <option value="benchmark">benchmark</option>
              </select>
              <span className="hint">{KIND_HELP[kind]}</span>
            </label>
            <label>
              Model
              <select value={modelId} onChange={(e) => setModelId(e.target.value)} required>
                <option value="" disabled>
                  {eligible.length ? "Choose…" : kind === "train" ? "No registered built-in models" : "No trained or uploaded models"}
                </option>
                {eligible.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} — {m.estimator} ({m.task})
                  </option>
                ))}
              </select>
              <span className="hint">
                <Link to="/models">Register a model</Link>
              </span>
            </label>
            <label>
              Dataset version
              <select value={dvId} onChange={(e) => setDvId(e.target.value)} required>
                <option value="" disabled>
                  Choose…
                </option>
                {versions.map(({ d, v }) => (
                  <option key={v.id} value={v.id}>
                    {d.name} v{v.version} ({v.n_rows.toLocaleString()} rows{v.target_column ? `, target ${v.target_column}` : ", no target"})
                  </option>
                ))}
              </select>
            </label>
            <label>
              Name
              <input name="name" required maxLength={200} defaultValue={model && dv ? `${model.name} on ${dv.d.name}` : ""} key={`${modelId}-${dvId}`} />
            </label>
          </div>
          {needsTarget && <div className="alert alert-warn">This dataset version has no target column, so supervised models cannot use it.</div>}
        </Card>

        {model && (
          <>
            <Card title={kind === "predict" ? "Device" : "Data split and device"}>
              <div className="fields">
                {kind !== "predict" && (
                  <label>
                    Test fraction
                    <input name="test_size" type="number" step="0.05" min="0.05" max="0.9" defaultValue="0.2" required />
                  </label>
                )}
                {caps?.iterative && kind === "train" && (
                  <label>
                    Validation fraction
                    <input name="val_size" type="number" step="0.05" min="0" max="0.5" defaultValue="0" />
                    <span className="hint">Needed for early stopping on validation loss.</span>
                  </label>
                )}
                {kind !== "predict" && (
                  <label>
                    Seed
                    <input name="seed" type="number" min="0" defaultValue="42" required />
                  </label>
                )}
                {kind === "train" && model.task !== "clustering" && (
                  <label>
                    Cross-validation
                    <select value={folds} onChange={(e) => (setFolds(Number(e.target.value)), Number(e.target.value) && setEarly(false))}>
                      <option value={0}>off</option>
                      <option value={3}>3 folds</option>
                      <option value={5}>5 folds</option>
                      <option value={10}>10 folds</option>
                    </select>
                    <span className="hint">On the training rows only; the test split stays unseen.</span>
                  </label>
                )}
                <label>
                  Device
                  <select name="device" defaultValue="auto">
                    <option value="auto">auto ({devices.find((d) => d !== "cpu") ?? "cpu"})</option>
                    {devices.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))}
                  </select>
                  <span className="hint">Only devices this model supports and this machine has.</span>
                </label>
                <label>
                  CPU threads
                  <input name="threads" type="number" min="1" placeholder="library default" />
                </label>
              </div>
              {model.task === "classification" && kind !== "predict" && (
                <label className="inline" style={{ marginTop: "0.5rem" }}>
                  <input name="stratify" type="checkbox" defaultChecked /> Stratify split by class
                </label>
              )}
            </Card>

            {kind === "train" && caps?.iterative && (
              <Card title="Training (iterative model)">
                <div className="fields">
                  <label>
                    Epochs
                    <input name="epochs" type="number" min="1" defaultValue="20" />
                  </label>
                  <label>
                    Batch size
                    <input name="batch_size" type="number" min="1" placeholder="model default" />
                  </label>
                  <label>
                    Learning rate
                    <input name="learning_rate" type="number" step="any" min="0" placeholder="model default" />
                  </label>
                  <label>
                    Patience
                    <input name="patience" type="number" min="1" defaultValue="5" disabled={!early} />
                  </label>
                  <label>
                    Checkpoint every (epochs)
                    <input name="checkpoint_every" type="number" min="0" defaultValue="0" />
                    <span className="hint">0 = none. A cancelled or failed run can resume from its last checkpoint.</span>
                  </label>
                </div>
                <label className="inline" style={{ marginTop: "0.5rem" }}>
                  <input type="checkbox" checked={early} disabled={folds > 0} onChange={(e) => setEarly(e.target.checked)} /> Early stopping
                  {folds > 0 && " (not available with cross-validation)"}
                </label>
              </Card>
            )}

            {kind !== "predict" && (
            <Card title="Metrics">
              {!metrics.data && <Loading />}
              <div className="fields">
                {metrics.data?.map((m) => (
                  <label key={m.name} className="inline" title={m.description}>
                    <input
                      type="checkbox"
                      checked={chosen.has(m.name)}
                      onChange={(e) => {
                        const s = new Set(chosen);
                        if (e.target.checked) s.add(m.name);
                        else s.delete(m.name);
                        setChosen(s);
                      }}
                    />
                    {m.name}
                  </label>
                ))}
              </div>
              <p className="hint">Only metrics that apply to a {model.task} model are offered.</p>
            </Card>
            )}

            {kind !== "predict" && (
            <Card title="Inference benchmark">
              {kind !== "benchmark" && (
                <label className="inline">
                  <input type="checkbox" checked={bench} onChange={(e) => setBench(e.target.checked)} /> Benchmark inference after{" "}
                  {kind === "train" ? "training" : "evaluation"}
                </label>
              )}
              {(bench || kind === "benchmark") && (
                <div className="fields" style={{ marginTop: "0.5rem" }}>
                  <label>
                    Repetitions
                    <input name="repetitions" type="number" min="1" max="10000" defaultValue="30" />
                  </label>
                  <label>
                    Batch sizes
                    <input name="batch_sizes" defaultValue="1, 32, 256" pattern="^\s*\d+(\s*,\s*\d+)*\s*$" title="Comma-separated positive integers" />
                  </label>
                </div>
              )}
            </Card>
            )}
          </>
        )}
        <ErrorBox error={err} />
        <div>
          <button className="primary" disabled={busy || !modelId || !dvId || !!needsTarget}>
            {busy ? "Queuing…" : "Start experiment"}
          </button>
        </div>
      </form>
    </>
  );
}
