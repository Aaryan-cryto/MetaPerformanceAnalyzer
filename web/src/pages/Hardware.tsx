import { useEffect, useState } from "react";
import { api, useApi } from "../api";
import { Badge, Card, ErrorBox, fmtBytes, fmtNum, KV, LineChart, Loading, PageHeader, Stat } from "../ui";

interface Profile {
  os: string;
  os_version: string;
  arch: string;
  cpu_model: string;
  cpu_cores_physical: number;
  cpu_cores_logical: number;
  ram_total_bytes: number;
  ram_available_bytes: number;
  disk_free_bytes: number;
  python_version: string;
  apple_silicon: boolean;
  gpu_name: string | null;
  gpu_cores: number | null;
  accelerators: { kind: string; framework: string; name: string; available: boolean; verified: boolean; detail: string | null }[];
}
interface Live {
  cpu_percent: number;
  cpu_percent_per_core: number[];
  ram_used_bytes: number;
  ram_total_bytes: number;
  ram_percent: number;
  load_average: number[] | null;
  gpu: unknown;
  gpu_note: string | null;
}

const POLL_MS = 2000;
const KEEP = 90;

export default function Hardware() {
  const hw = useApi<Profile>("/hardware");
  const [live, setLive] = useState<Live>();
  const [hist, setHist] = useState<[number, number, number][]>([]);
  const [err, setErr] = useState<Error>();

  useEffect(() => {
    let stop = false;
    const t0 = Date.now();
    const tick = () =>
      api<Live>("/hardware/live").then(
        (l) => {
          if (stop) return;
          setLive(l);
          setErr(undefined);
          setHist((h) => [...h, [(Date.now() - t0) / 1000, l.cpu_percent, l.ram_percent] as [number, number, number]].slice(-KEEP));
        },
        (e) => !stop && setErr(e),
      );
    tick();
    const id = setInterval(tick, POLL_MS);
    return () => {
      stop = true;
      clearInterval(id);
    };
  }, []);

  return (
    <>
      <PageHeader title="Hardware">
        Detected hardware and live utilisation of this machine, refreshed every {POLL_MS / 1000} s. Accelerators are marked verified only after a
        test allocation succeeded.
      </PageHeader>
      <ErrorBox error={hw.error || err} />
      {live && (
        <div className="stats">
          <Stat label="CPU" value={`${fmtNum(live.cpu_percent, 3)}%`} />
          <Stat label="Memory used" value={`${fmtNum(live.ram_percent, 3)}%`} hint={`${fmtBytes(live.ram_used_bytes)} of ${fmtBytes(live.ram_total_bytes)}`} />
          <Stat label="Load average (1/5/15 min)" value={live.load_average ? live.load_average.map((x) => x.toFixed(2)).join(" / ") : "—"} />
          <Stat label="GPU utilisation" value={live.gpu ? String(live.gpu) : "unavailable"} hint={live.gpu_note ?? undefined} />
        </div>
      )}
      <div className="grid grid-2">
        <Card title="Utilisation over time">
          <LineChart
            xLabel="seconds since page opened"
            yLabel="percent"
            series={[
              { name: "CPU", points: hist.map(([t, c]) => [t, c]) },
              { name: "memory", points: hist.map(([t, , m]) => [t, m]) },
            ]}
          />
        </Card>
        <Card title="Per-core CPU">
          {live ? (
            <>
              <div className="bars" role="img" aria-label={`Per-core CPU: ${live.cpu_percent_per_core.map((c) => Math.round(c)).join(", ")} percent`}>
                {live.cpu_percent_per_core.map((c, i) => (
                  <div key={i} className="bar" style={{ height: `${Math.max(2, c)}%` }} title={`core ${i}: ${c}%`} />
                ))}
              </div>
              <p className="small muted">{live.cpu_percent_per_core.length} logical cores, 0–100% each.</p>
            </>
          ) : (
            <Loading />
          )}
        </Card>
      </div>
      <Card title="Detected hardware">
        {!hw.data && !hw.error && <Loading what="Detecting" />}
        {hw.data && (
          <>
            <KV
              rows={[
                ["CPU", `${hw.data.cpu_model} (${hw.data.cpu_cores_physical} physical / ${hw.data.cpu_cores_logical} logical cores)`],
                ["Memory", fmtBytes(hw.data.ram_total_bytes)],
                ["Free disk", fmtBytes(hw.data.disk_free_bytes)],
                ["OS", `${hw.data.os} ${hw.data.os_version} (${hw.data.arch})`],
                ["GPU", hw.data.gpu_name ? `${hw.data.gpu_name}${hw.data.gpu_cores ? `, ${hw.data.gpu_cores} cores` : ""}` : "—"],
                ["Python", hw.data.python_version],
              ]}
            />
            <h3>Accelerators</h3>
            {hw.data.accelerators.length === 0 ? (
              <p className="muted">None detected. All models run on the CPU.</p>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Accelerator</th>
                      <th>Framework</th>
                      <th>Status</th>
                      <th>Detail</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hw.data.accelerators.map((a) => (
                      <tr key={`${a.kind}-${a.framework}`}>
                        <td>
                          {a.name} <code>{a.kind}</code>
                        </td>
                        <td>{a.framework}</td>
                        <td>{a.verified ? <Badge tone="good">verified</Badge> : a.available ? <Badge tone="warn">detected, unverified</Badge> : <Badge>unavailable</Badge>}</td>
                        <td className="small">{a.detail ?? ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </Card>
    </>
  );
}
