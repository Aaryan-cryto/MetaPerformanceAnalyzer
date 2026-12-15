import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { post, useApi, type Dataset, type Page } from "../api";
import { Card, ErrorBox, fmtBytes, fmtDate, Loading, PageHeader } from "../ui";

export default function Datasets() {
  const list = useApi<Page<Dataset>>("/datasets?limit=500");
  const formats = useApi<{ extensions: string[] }>("/datasets/formats");
  const info = useApi<{ max_upload_bytes: number }>("/system/info");
  const nav = useNavigate();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<Error>();

  async function upload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const fd = new FormData(e.currentTarget);
    if (!fd.get("target_column")) fd.delete("target_column");
    if (!fd.get("description")) fd.delete("description");
    setBusy(true);
    setErr(undefined);
    try {
      const d = await post<Dataset>("/datasets", fd);
      nav(`/datasets/${d.id}`);
    } catch (x) {
      setErr(x as Error);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader title="Datasets">
        Upload tabular data. Each upload is validated, profiled and fingerprinted, and new uploads become new versions, so experiments always
        point at the exact data they used.
      </PageHeader>
      <Card title="Upload a dataset">
        <form className="stack" onSubmit={upload}>
          <div className="fields">
            <label>
              File
              <input name="file" type="file" required accept={formats.data?.extensions.join(",")} />
              <span className="hint">
                {formats.data ? formats.data.extensions.join(" ") : "…"}
                {info.data && ` · up to ${fmtBytes(info.data.max_upload_bytes)}`}
              </span>
            </label>
            <label>
              Name
              <input name="name" required maxLength={200} />
            </label>
            <label>
              Target column
              <input name="target_column" maxLength={255} />
              <span className="hint">Optional. Needed for supervised experiments and the Advisor.</span>
            </label>
            <label>
              Description
              <input name="description" maxLength={5000} />
            </label>
          </div>
          <ErrorBox error={err} />
          <div>
            <button className="primary" disabled={busy}>
              {busy ? "Uploading and profiling…" : "Upload"}
            </button>
          </div>
        </form>
      </Card>
      <Card title={`All datasets${list.data ? ` (${list.data.total})` : ""}`}>
        <ErrorBox error={list.error} />
        {!list.data && !list.error && <Loading />}
        {list.data && list.data.items.length === 0 && <p className="muted">No datasets yet.</p>}
        {list.data && list.data.items.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th className="num">Versions</th>
                  <th className="num">Rows × columns (latest)</th>
                  <th>Target</th>
                  <th className="num">Size</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {list.data.items.map((d) => {
                  const v = d.versions?.[d.versions.length - 1];
                  return (
                    <tr key={d.id}>
                      <td>
                        <Link to={`/datasets/${d.id}`}>{d.name}</Link>
                      </td>
                      <td className="num">{d.versions?.length ?? 0}</td>
                      <td className="num">{v ? `${v.n_rows.toLocaleString()} × ${v.n_columns}` : "—"}</td>
                      <td>{v?.target_column ?? <span className="muted">none</span>}</td>
                      <td className="num">{fmtBytes(v?.size_bytes)}</td>
                      <td className="small">{fmtDate(d.created_at)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
