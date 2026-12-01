import { useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { del, post, useApi, type Dataset, type DatasetVersionDetail } from "../api";
import { Badge, Card, ErrorBox, fmtBytes, fmtDate, fmtNum, KV, Loading, PageHeader } from "../ui";

interface Column {
  name: string;
  dtype: string;
  kind: string;
  missing: number;
  missing_pct: number;
  unique: number;
  mean?: number;
  std?: number;
  min?: number;
  max?: number;
  top_values?: { value: string; count: number }[];
}
interface Profile {
  n_rows: number;
  n_columns: number;
  memory_bytes: number;
  duplicate_rows: number;
  missing_pct: number;
  warnings: string[];
  columns: Column[];
  target?: { column: string; suggested_task: string; missing: number; n_classes?: number; imbalance_ratio?: number; classes?: { label: string; count: number }[] };
}
interface Preview {
  columns: string[];
  rows: unknown[][];
  total_rows: number;
  offset: number;
}
interface SplitPreview {
  sizes: Record<string, number>;
  seed: number;
  class_balance?: Record<string, Record<string, number>>;
}

const PAGE = 20;

export default function DatasetDetail() {
  const { id } = useParams();
  const nav = useNavigate();
  const ds = useApi<Dataset>(`/datasets/${id}`);
  const [vid, setVid] = useState<string>();
  useEffect(() => {
    const vs = ds.data?.versions;
    if (vs?.length && !vs.some((v) => v.id === vid)) setVid(vs[vs.length - 1].id);
  }, [ds.data, vid]);
  const ver = useApi<DatasetVersionDetail>(vid ? `/datasets/versions/${vid}` : null);
  const [offset, setOffset] = useState(0);
  const preview = useApi<Preview>(vid ? `/datasets/versions/${vid}/preview?limit=${PAGE}&offset=${offset}` : null);
  const [split, setSplit] = useState<SplitPreview>();
  const [splitErr, setSplitErr] = useState<Error>();
  const [actionErr, setActionErr] = useState<Error>();
  const [busy, setBusy] = useState(false);

  if (ds.error) return <ErrorBox error={ds.error} />;
  if (!ds.data) return <Loading />;
  const profile = ver.data?.profile as Profile | undefined;
  const difficulty = ver.data?.difficulty as { score: number; category: string; kind: string; note: string } | null | undefined;
  const isClassification = profile?.target?.suggested_task === "classification";

  async function runSplit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    setSplitErr(undefined);
    try {
      setSplit(
        await post<SplitPreview>(`/datasets/versions/${vid}/split-preview?seed=${f.get("seed")}`, {
          test_size: Number(f.get("test_size")),
          val_size: Number(f.get("val_size")),
          stratify: f.get("stratify") === "on",
          shuffle: true,
        }),
      );
    } catch (x) {
      setSplitErr(x as Error);
    }
  }

  async function newVersion(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const fd = new FormData(form);
    if (!fd.get("target_column")) fd.delete("target_column");
    setBusy(true);
    setActionErr(undefined);
    try {
      await post(`/datasets/${id}/versions`, fd);
      setVid(undefined);
      ds.reload();
      form.reset();
    } catch (x) {
      setActionErr(x as Error);
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    if (!confirm(`Delete dataset "${ds.data!.name}" and all its versions? This cannot be undone.`)) return;
    try {
      await del(`/datasets/${id}`);
      nav("/datasets");
    } catch (x) {
      setActionErr(x as Error);
    }
  }

  return (
    <>
      <PageHeader title={ds.data.name}>{ds.data.description}</PageHeader>
      <div className="row" style={{ marginBottom: "1rem" }}>
        <label className="inline">
          Version
          <select value={vid ?? ""} onChange={(e) => (setVid(e.target.value), setOffset(0), setSplit(undefined))}>
            {ds.data.versions?.map((v) => (
              <option key={v.id} value={v.id}>
                v{v.version} — {v.original_filename} ({fmtDate(v.created_at)})
              </option>
            ))}
          </select>
        </label>
        <span className="spacer" />
        {vid && <Link className="button primary" to={`/experiments/new?dv=${vid}`}>Run an experiment</Link>}
        {vid && isClassification && <Link className="button" to={`/advisor?dv=${vid}`}>Predict model trade-offs</Link>}
        <button className="danger" onClick={remove}>
          Delete dataset
        </button>
      </div>
      <ErrorBox error={actionErr} />
      <ErrorBox error={ver.error} />
      {!ver.data && !ver.error && <Loading what="Loading profile" />}
      {ver.data && profile && (
        <>
          <Card title="Profile">
            <KV
              rows={[
                ["Rows × columns", `${profile.n_rows.toLocaleString()} × ${profile.n_columns}`],
                ["File", `${ver.data.original_filename} (${ver.data.format}, ${fmtBytes(ver.data.size_bytes)})`],
                ["In memory", fmtBytes(profile.memory_bytes)],
                ["Missing cells", `${fmtNum(profile.missing_pct, 3)}%`],
                ["Duplicate rows", profile.duplicate_rows.toLocaleString()],
                ["Fingerprint", <code key="f" title={ver.data.fingerprint}>{ver.data.fingerprint.slice(0, 16)}…</code>],
                [
                  "Target",
                  profile.target ? (
                    <span key="t">
                      <code>{profile.target.column}</code> → suggested task <strong>{profile.target.suggested_task}</strong>
                      {profile.target.n_classes !== undefined && `, ${profile.target.n_classes} classes, imbalance ${fmtNum(profile.target.imbalance_ratio ?? null)}×`}
                    </span>
                  ) : (
                    <span key="t" className="muted">
                      none (unsupervised only)
                    </span>
                  ),
                ],
                [
                  "Difficulty",
                  difficulty ? (
                    <span key="d" title={difficulty.note}>
                      {difficulty.category} ({fmtNum(difficulty.score)}) <Badge tone="warn">{difficulty.kind}</Badge>
                    </span>
                  ) : (
                    "—"
                  ),
                ],
              ]}
            />
            {profile.warnings.length > 0 && (
              <div className="alert alert-warn">
                <ul>
                  {profile.warnings.map((w) => (
                    <li key={w}>{w}</li>
                  ))}
                </ul>
              </div>
            )}
          </Card>
          <Card title="Columns">
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>Kind</th>
                    <th>Dtype</th>
                    <th className="num">Missing</th>
                    <th className="num">Unique</th>
                    <th>Summary</th>
                  </tr>
                </thead>
                <tbody>
                  {profile.columns.map((c) => (
                    <tr key={c.name}>
                      <td>
                        <code>{c.name}</code> {c.name === ver.data!.target_column && <Badge tone="info">target</Badge>}
                      </td>
                      <td>{c.kind}</td>
                      <td>{c.dtype}</td>
                      <td className="num">{fmtNum(c.missing_pct, 3)}%</td>
                      <td className="num">{c.unique.toLocaleString()}</td>
                      <td className="small">
                        {c.mean !== undefined
                          ? `mean ${fmtNum(c.mean)} · sd ${fmtNum(c.std)} · range ${fmtNum(c.min)}–${fmtNum(c.max)}`
                          : c.top_values?.slice(0, 3).map((t) => `${t.value} (${t.count})`).join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
      <Card title="Data preview">
        <ErrorBox error={preview.error} />
        {preview.data && (
          <>
            <div className="table-wrap nowrap">
              <table>
                <thead>
                  <tr>
                    <th className="num">#</th>
                    {preview.data.columns.map((c) => (
                      <th key={c}>{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.data.rows.map((r, i) => (
                    <tr key={i}>
                      <td className="num muted">{offset + i + 1}</td>
                      {r.map((v, j) => (
                        <td key={j}>{v === null ? <span className="muted">null</span> : String(v)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="row" style={{ marginTop: "0.5rem" }}>
              <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
                Previous
              </button>
              <button disabled={offset + PAGE >= preview.data.total_rows} onClick={() => setOffset(offset + PAGE)}>
                Next
              </button>
              <span className="muted small">
                Rows {offset + 1}–{Math.min(offset + PAGE, preview.data.total_rows)} of {preview.data.total_rows.toLocaleString()}
              </span>
            </div>
          </>
        )}
      </Card>
      <div className="grid grid-2">
        <Card title="Split preview">
          <form className="stack" onSubmit={runSplit}>
            <div className="fields">
              <label>
                Test fraction
                <input name="test_size" type="number" step="0.05" min="0.05" max="0.9" defaultValue="0.2" required />
              </label>
              <label>
                Validation fraction
                <input name="val_size" type="number" step="0.05" min="0" max="0.5" defaultValue="0" required />
              </label>
              <label>
                Seed
                <input name="seed" type="number" min="0" defaultValue="42" required />
              </label>
            </div>
            <label className="inline">
              <input name="stratify" type="checkbox" defaultChecked /> Stratify by target
            </label>
            <div>
              <button>Preview split</button>
            </div>
          </form>
          <ErrorBox error={splitErr} />
          {split && (
            <div className="table-wrap" style={{ marginTop: "0.75rem" }}>
              <table>
                <thead>
                  <tr>
                    <th>Part</th>
                    <th className="num">Rows</th>
                    {split.class_balance && <th>Class counts</th>}
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(split.sizes).map(([k, n]) => (
                    <tr key={k}>
                      <td>{k}</td>
                      <td className="num">{n.toLocaleString()}</td>
                      {split.class_balance && (
                        <td className="small">
                          {Object.entries(split.class_balance[k] ?? {})
                            .map(([c, cnt]) => `${c}: ${cnt}`)
                            .join(", ") || "—"}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
        <Card title="Upload a new version">
          <form className="stack" onSubmit={newVersion}>
            <label>
              File
              <input name="file" type="file" required />
            </label>
            <label>
              Target column
              <input name="target_column" defaultValue={ver.data?.target_column ?? ""} />
            </label>
            <div>
              <button disabled={busy}>{busy ? "Uploading…" : "Upload version"}</button>
            </div>
          </form>
        </Card>
      </div>
      {ver.data && Object.keys(ver.data.meta_features).length > 0 && (
        <Card title="Meta-features">
          <details>
            <summary>Show {Object.keys(ver.data.meta_features).length} meta-features (used by the Advisor)</summary>
            <KV rows={Object.entries(ver.data.meta_features).map(([k, v]) => [k, typeof v === "number" ? fmtNum(v, 4) : String(v)])} />
          </details>
        </Card>
      )}
    </>
  );
}
