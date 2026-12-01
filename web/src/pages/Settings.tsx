import { useState } from "react";
import { API, useApi, type Framework } from "../api";
import { Badge, Card, ErrorBox, fmtBytes, fmtSeconds, KV, Loading, PageHeader } from "../ui";

type Theme = "system" | "light" | "dark";
const KEY = "mpa-theme";

export const savedTheme = (): Theme => (localStorage.getItem(KEY) as Theme) || "system";

export function applyTheme(t: Theme) {
  const dark = t === "dark" || (t === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}

interface Info {
  version: string;
  mode: string;
  home: string;
  database: string;
  max_upload_bytes: number;
  max_concurrent_jobs: number;
  job_memory_limit_mb: number;
  job_timeout_s: number;
  pickle_loading_permitted: boolean;
  frameworks: Framework[];
}

export default function Settings() {
  const info = useApi<Info>("/system/info");
  const health = useApi<{ status: string; db: string; scheduler_active_jobs: number; uptime_s: number }>("/system/health");
  const [theme, setTheme] = useState<Theme>(savedTheme());

  function choose(t: Theme) {
    setTheme(t);
    localStorage.setItem(KEY, t);
    applyTheme(t);
  }

  return (
    <>
      <PageHeader title="Settings & docs" />
      <Card title="Appearance">
        <fieldset>
          <legend>Theme</legend>
          <div className="row">
            {(["system", "light", "dark"] as Theme[]).map((t) => (
              <label key={t} className="inline">
                <input type="radio" name="theme" checked={theme === t} onChange={() => choose(t)} /> {t}
              </label>
            ))}
          </div>
        </fieldset>
      </Card>
      <Card title="Server">
        <ErrorBox error={info.error || health.error} />
        {!info.data && !info.error && <Loading />}
        {info.data && (
          <KV
            rows={[
              ["Version", info.data.version],
              ["Mode", info.data.mode],
              ["Health", health.data ? <Badge key="h" tone={health.data.status === "ok" ? "good" : "bad"}>{`${health.data.status}, database ${health.data.db}`}</Badge> : "…"],
              ["Active jobs", health.data?.scheduler_active_jobs ?? "…"],
              ["Data directory", <code key="d">{info.data.home}</code>],
              ["Database", info.data.database],
              ["Upload limit", fmtBytes(info.data.max_upload_bytes)],
              ["Concurrent jobs", info.data.max_concurrent_jobs],
              ["Memory limit per job", `${info.data.job_memory_limit_mb} MB`],
              ["Job timeout", fmtSeconds(info.data.job_timeout_s)],
              ["Pickle/joblib uploads", info.data.pickle_loading_permitted ? "allowed with explicit trust" : "disabled"],
            ]}
          />
        )}
        <p className="small muted">
          These are set with <code>MPA_*</code> environment variables or a <code>.env</code> file when the server starts (see{" "}
          <code>.env.example</code>); they cannot be changed from the browser.
        </p>
      </Card>
      <Card title="Documentation">
        <ul>
          <li>
            <a href={`${API}/docs`} target="_blank" rel="noreferrer">
              Interactive API reference
            </a>{" "}
            (OpenAPI; also at <code>{API}/openapi.json</code>)
          </li>
        </ul>
        <p>In the repository:</p>
        <ul className="small">
          <li>
            <code>README.md</code>: installation and quick start
          </li>
          <li>
            <code>PROBLEM_STATEMENT.md</code>: what the Advisor predicts, how it was validated, and its limits
          </li>
          <li>
            <code>API_DOCUMENTATION.md</code>, <code>ARCHITECTURE.md</code>, <code>DATABASE_SCHEMA.md</code>
          </li>
          <li>
            <code>MODEL_SUPPORT_MATRIX.md</code>, <code>HARDWARE_COMPATIBILITY.md</code>: what is supported and verified
          </li>
        </ul>
      </Card>
    </>
  );
}
