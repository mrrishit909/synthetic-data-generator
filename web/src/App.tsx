import { useEffect, useRef, useState } from "react";
import { Heatmap, type Hist, Histogram } from "./Charts";

const STATIC = import.meta.env.VITE_STATIC === "1";
type Role = "model" | "pii" | "id" | "drop";
interface ColCfg { role: Role; pii_kind: string | null; force_dp: boolean; lo: number | null; hi: number | null }
interface Config { columns: Record<string, ColCfg>; epsilon: number | null; rows: number | null; epochs: number; target: string | null }
interface ProfCol { name: string; kind: string; null_rate: number; distinct: number; pii: string | null; min?: number; max?: number }
interface Profile { rows: number; columns: ProfCol[]; constraints: { type: string; column?: string; determinant?: string; dependent?: string }[] }
interface Report {
  dataset: { rows: number; training_rows: number; holdout_rows: number; synthetic_rows: number }; config: Config;
  privacy: { dp_training: boolean; epsilon_total?: number; epsilon_metadata?: number; delta_total?: number; noise_multiplier?: number; max_grad_norm?: number;
    columns_with_metadata_read_from_data?: string[]; columns_with_private_metadata?: string[]; lookups_read_from_data?: { determinant: string; dependent: string }[] };
  fidelity: {
    columns: { name: string; js_distance: number; wasserstein_over_std?: number; histogram: Hist }[];
    summary: { mean_js_distance: number; mean_wasserstein_over_std: number | null; pearson_mean_abs_diff: number | null; mutual_information_mean_abs_diff: number };
    mutual_information: { columns: string[]; real: number[][]; synthetic: number[][] };
    privacy_checks: { exact_copies_of_training_rows: { synthetic: number; real_holdout_baseline: number };
      distance_to_closest_training_row: { synthetic_median: number; holdout_median: number; synthetic_5th_percentile: number; holdout_5th_percentile: number } };
    ml_utility: { target: string; auc_trained_on_real?: number; auc_trained_on_synthetic?: number; note?: string } | null;
  };
  roles: { pii_replaced: string[]; ids_regenerated: string[]; dropped: string[] };
}
interface Recorded { label: string; slug: string; seconds: number; report: Report; sample: { columns: string[]; rows: (string | number | null)[][] } }

const token = () => sessionStorage.getItem("token") ?? "";
async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`/api/${path}`, { ...init, headers: { Authorization: `Bearer ${token()}`, ...(init.headers ?? {}) } });
  if (!res.ok) throw new Error(`${res.status}: ${JSON.stringify((await res.json().catch(() => ({}))).detail ?? res.statusText)}`);
  return res.json();
}
const pct = (v: number) => `${(v * 100).toFixed(v > 0 && v < 0.01 ? 2 : 1)}%`;

function Wizard({ profile, config, setConfig, locked }: { profile: Profile; config: Config; setConfig: (c: Config) => void; locked: boolean }) {
  const set = (name: string, patch: Partial<ColCfg>) => setConfig({ ...config, columns: { ...config.columns, [name]: { ...config.columns[name], ...patch } } });
  const numeric = (c: ProfCol) => c.kind === "integer" || c.kind === "float";
  return (
    <div className="scroll">
      <table className="wizard">
        <thead><tr><th>Column</th><th>Type</th><th className="num">Missing</th><th className="num">Distinct</th><th>Found</th><th>Role</th><th>Force DP</th><th>Public bounds</th></tr></thead>
        <tbody>
          {profile.columns.map((c) => {
            const cc = config.columns[c.name] ?? { role: "drop", pii_kind: null, force_dp: false, lo: null, hi: null };
            return (
              <tr key={c.name} className={cc.role}>
                <td><b>{c.name}</b></td><td>{c.kind}</td><td className="num">{pct(c.null_rate)}</td><td className="num">{c.distinct.toLocaleString()}</td>
                <td>{c.pii ? <span className="pill warn">PII: {c.pii}</span> : c.kind === "id" ? <span className="pill">unique key</span> : ""}</td>
                <td><select value={cc.role} disabled={locked} aria-label={`Role of ${c.name}`} onChange={(e) => set(c.name, { role: e.target.value as Role, force_dp: false })}>
                  <option value="model">model</option><option value="pii">replace with mock</option><option value="id">new ids</option><option value="drop">drop</option></select></td>
                <td>{cc.role === "model" && <input type="checkbox" checked={cc.force_dp} disabled={locked || config.epsilon === null} aria-label={`Force differential privacy on ${c.name}`}
                  onChange={(e) => set(c.name, { force_dp: e.target.checked, lo: cc.lo ?? c.min ?? null, hi: cc.hi ?? c.max ?? null })} />}</td>
                <td>{cc.role === "model" && cc.force_dp && numeric(c) && <span className="bounds">
                  <input type="number" value={cc.lo ?? ""} disabled={locked} aria-label={`Lower bound of ${c.name}`} onChange={(e) => set(c.name, { lo: e.target.value === "" ? null : Number(e.target.value) })} />
                  to <input type="number" value={cc.hi ?? ""} disabled={locked} aria-label={`Upper bound of ${c.name}`} onChange={(e) => set(c.name, { hi: e.target.value === "" ? null : Number(e.target.value) })} /></span>}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function ReportView({ r, sample, links }: { r: Report; sample?: Recorded["sample"]; links: { csv?: string; html: string } }) {
  const f = r.fidelity, p = r.privacy, ml = f.ml_utility, pc = f.privacy_checks;
  const mi = f.mutual_information;
  const diff = mi.synthetic.map((row, i) => row.map((v, j) => v - mi.real[i][j]));
  const outside = p.columns_with_metadata_read_from_data ?? [];
  return (
    <>
      <div className="tiles">
        <div className="tile"><span>Distributions</span><b>{f.summary.mean_js_distance.toFixed(3)}</b><small>mean Jensen-Shannon distance (0 = identical, 1 = disjoint)</small></div>
        {f.summary.mean_wasserstein_over_std !== null && <div className="tile"><span>Numeric columns</span><b>{f.summary.mean_wasserstein_over_std.toFixed(3)}</b><small>mean Wasserstein distance, in standard deviations</small></div>}
        <div className="tile"><span>Dependencies kept</span><b>{f.summary.mutual_information_mean_abs_diff.toFixed(3)}</b><small>mean absolute change in mutual information between columns</small></div>
        {ml?.auc_trained_on_synthetic !== undefined && <div className="tile"><span>Useful for ML</span><b>{ml.auc_trained_on_synthetic.toFixed(3)} <i>vs {ml.auc_trained_on_real?.toFixed(3)}</i></b><small>AUC predicting {ml.target}: trained on synthetic vs on real, tested on real held-out rows</small></div>}
        <div className="tile"><span>Privacy budget</span><b>{p.dp_training ? `ε = ${p.epsilon_total}` : "none"}</b><small>{p.dp_training ? `δ = ${p.delta_total?.toExponential(1)} · noise ×${p.noise_multiplier} · clip ${p.max_grad_norm}` : "trained without differential privacy"}</small></div>
        <div className="tile"><span>Copied rows</span><b>{pct(pc.exact_copies_of_training_rows.synthetic)}</b><small>synthetic rows identical to a training row (real held-out rows: {pct(pc.exact_copies_of_training_rows.real_holdout_baseline)})</small></div>
      </div>

      <section>
        <h2>Privacy</h2>
        {p.dp_training
          ? <p className="box ok"><b>Guarantee.</b> Training used DP-SGD: each row's gradient clipped to {p.max_grad_norm}, Gaussian noise ×{p.noise_multiplier}. Together with the private category lists this satisfies (ε = {p.epsilon_total}, δ = {p.delta_total?.toExponential(1)})-differential privacy for adding or removing one training row.</p>
          : <p className="box warn"><b>No formal guarantee.</b> This run did not use differential privacy. The measurements below found no copied rows, but measurements are evidence, not proof.</p>}
        {p.dp_training && outside.length > 0 && <p className="box warn"><b>Outside the guarantee.</b> Category lists or bin edges of {outside.length} column{outside.length === 1 ? "" : "s"} were read straight from the data ({outside.join(", ")}), so rare categories and exact minimum / maximum values can appear in the output.{(p.lookups_read_from_data ?? []).length > 0 && ` Lookup tables read from the data: ${p.lookups_read_from_data!.map((x) => `${x.determinant} → ${x.dependent}`).join(", ")}.`} Flag those columns “Force DP” to close this.</p>}
        {p.dp_training && outside.length === 0 && <p className="box ok"><b>Nothing outside it.</b> Every column's category list came from a private histogram or from declared public bounds.</p>}
        <div className="scroll"><table>
          <thead><tr><th>Measured check</th><th className="num">Synthetic rows</th><th className="num">Real held-out rows</th></tr></thead>
          <tbody>
            <tr><td>Identical to a training row</td><td className="num">{pct(pc.exact_copies_of_training_rows.synthetic)}</td><td className="num">{pct(pc.exact_copies_of_training_rows.real_holdout_baseline)}</td></tr>
            <tr><td>Distance to closest training row, median</td><td className="num">{pc.distance_to_closest_training_row.synthetic_median}</td><td className="num">{pc.distance_to_closest_training_row.holdout_median}</td></tr>
            <tr><td>Distance to closest training row, 5th percentile</td><td className="num">{pc.distance_to_closest_training_row.synthetic_5th_percentile}</td><td className="num">{pc.distance_to_closest_training_row.holdout_5th_percentile}</td></tr>
          </tbody></table></div>
        <p className="dim">Synthetic rows sitting closer to training rows than real held-out rows do would suggest memorisation. Replaced with mock values: {r.roles.pii_replaced.join(", ") || "none"}. New ids: {r.roles.ids_regenerated.join(", ") || "none"}.</p>
      </section>

      <section>
        <h2>Distributions, column by column</h2>
        <p className="legend"><i className="sw real" />Real (training rows)<i className="sw syn" />Synthetic</p>
        <div className="grid">{f.columns.map((c) => <Histogram key={c.name} title={c.name} h={c.histogram} note={`JS ${c.js_distance.toFixed(3)}${c.wasserstein_over_std !== undefined ? ` · W/σ ${c.wasserstein_over_std.toFixed(3)}` : ""}`} />)}</div>
      </section>

      <section>
        <h2>Dependencies between columns <small>normalised mutual information, 0 to 1</small></h2>
        <div className="grid three">
          <Heatmap title="Real" columns={mi.columns} matrix={mi.real} />
          <Heatmap title="Synthetic" columns={mi.columns} matrix={mi.synthetic} />
          <Heatmap title="Synthetic − real" note="red = weaker, blue = stronger (×4)" columns={mi.columns} matrix={diff} diverging scale={4} />
        </div>
      </section>

      {sample && <section>
        <h2>First synthetic rows</h2>
        <div className="scroll"><table><thead><tr>{sample.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{sample.rows.map((row, i) => <tr key={i}>{row.map((v, j) => <td key={j}>{v === null ? <span className="dim">missing</span> : String(v)}</td>)}</tr>)}</tbody></table></div>
      </section>}
      <p className="downloads">{links.csv && <a className="button" href={links.csv}>Download synthetic CSV</a>}<a className="button" href={links.html} target="_blank" rel="noreferrer">Open the stand-alone report (HTML, prints to PDF)</a></p>
    </>
  );
}

export function App() {
  const [signedIn, setSignedIn] = useState(STATIC || !!token());
  const [error, setError] = useState("");
  const [dataset, setDataset] = useState<{ id: string; filename: string; profile: Profile } | null>(null);
  const [config, setConfig] = useState<Config | null>(null);
  const [recorded, setRecorded] = useState<Recorded[]>([]);
  const [pick, setPick] = useState(0);
  const [run, setRun] = useState<{ id: string; status: string; stage?: string; progress?: number; report?: Report; error?: string } | null>(null);
  const [blobs, setBlobs] = useState<{ csv?: string; html: string } | null>(null);
  const drop = useRef<HTMLLabelElement>(null);

  useEffect(() => {
    if (!STATIC) return;
    fetch("./data/demo.json").then((r) => r.json()).then((d: { filename: string; profile: Profile; runs: Recorded[] }) => {
      setDataset({ id: "demo", filename: d.filename, profile: d.profile });
      setRecorded(d.runs);
      setConfig(d.runs[0].report.config);
    }).catch((e) => setError(String(e)));
  }, []);
  useEffect(() => { if (STATIC && recorded[pick]) setConfig(recorded[pick].report.config); }, [pick, recorded]);

  const upload = async (file: File) => {
    setError(""); setRun(null);
    const body = new FormData();
    body.append("file", file);
    try {
      const d = await api<{ id: string; filename: string; profile: Profile; suggested_config: Config }>("datasets", { method: "POST", body });
      setDataset(d); setConfig(d.suggested_config);
    } catch (e) { setError(String(e)); if (String(e).includes("401")) { sessionStorage.removeItem("token"); setSignedIn(false); } }
  };
  const generate = async () => {
    if (!dataset || !config) return;
    setError(""); setBlobs(null);
    try {
      const { run_id } = await api<{ run_id: string }>(`datasets/${dataset.id}/runs`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(config) });
      for (;;) {
        const s = await api<{ status: string; stage?: string; progress?: number; report?: Report; error?: string }>(`runs/${run_id}`);
        setRun({ id: run_id, ...s });
        if (s.status !== "running") break;
        await new Promise((r) => setTimeout(r, 1000));
      }
      const file = async (name: string) => URL.createObjectURL(await (await fetch(`/api/runs/${run_id}/${name}`, { headers: { Authorization: `Bearer ${token()}` } })).blob());
      setBlobs({ csv: await file("synthetic.csv"), html: await file("report.html") });
    } catch (e) { setError(String(e)); }
  };

  if (!signedIn)
    return (
      <form className="signin" onSubmit={(e) => { e.preventDefault(); sessionStorage.setItem("token", String(new FormData(e.currentTarget).get("token"))); setSignedIn(true); }}>
        <h1>Synthetic Data Studio</h1>
        <label>API token<input name="token" type="password" required autoComplete="off" /></label>
        <button>Sign in</button>
      </form>
    );

  const report = STATIC ? recorded[pick]?.report : run?.report;
  const modeled = config ? Object.entries(config.columns).filter(([, c]) => c.role === "model").map(([n]) => n) : [];
  const fds = dataset?.profile.constraints.filter((c) => c.type === "functional_dependency") ?? [];
  return (
    <div className="viz-root">
      <header><h1>Synthetic Data Studio</h1>{dataset && <span className="dim">{dataset.filename} · {dataset.profile.rows.toLocaleString()} rows · {dataset.profile.columns.length} columns</span>}</header>
      {STATIC && <p className="banner">Demo: three recorded runs on a public census table (UCI Adult, 1994) with invented name / SSN / phone / e-mail columns added. Generating is disabled here; pick a recorded run below.</p>}
      {error && <p className="error" role="alert">{error}</p>}
      <main>
        <section>
          <h2>1 · Data</h2>
          {!STATIC && <label className="dropzone" ref={drop} onDragOver={(e) => { e.preventDefault(); drop.current?.classList.add("over"); }} onDragLeave={() => drop.current?.classList.remove("over")}
            onDrop={(e) => { e.preventDefault(); drop.current?.classList.remove("over"); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); }}>
            <input type="file" accept=".csv" hidden onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
            <b>Drop a CSV here</b> or click to choose one. It is profiled on the server; nothing is modeled until you press Generate.</label>}
          {dataset && fds.length > 0 && <p className="dim">Found: {fds.map((c) => `${c.determinant} determines ${c.dependent}`).join("; ")}. A determined column is looked up, not sampled.</p>}
        </section>
        {dataset && config && <>
          <section>
            <h2>2 · Schema <small>what happens to each column</small></h2>
            <Wizard profile={dataset.profile} config={config} setConfig={setConfig} locked={STATIC} />
          </section>
          <section>
            <h2>3 · Privacy and output</h2>
            {STATIC ? (
              <div className="seg" role="group" aria-label="Recorded run">
                {recorded.map((r, i) => <button key={r.slug} aria-pressed={pick === i} onClick={() => setPick(i)}>{r.label}</button>)}
              </div>
            ) : (
              <div className="controls">
                <label><input type="checkbox" checked={config.epsilon !== null} onChange={(e) => setConfig({ ...config, epsilon: e.target.checked ? 3 : null, columns: Object.fromEntries(Object.entries(config.columns).map(([n, c]) => [n, { ...c, force_dp: false }])) })} /> Differential privacy</label>
                {config.epsilon !== null && <label>ε (smaller = more private) <input type="number" min={0.1} max={100} step={0.1} value={config.epsilon} onChange={(e) => setConfig({ ...config, epsilon: Number(e.target.value) || 1 })} /></label>}
                <label>Rows to generate <input type="number" min={1} value={config.rows ?? dataset.profile.rows} onChange={(e) => setConfig({ ...config, rows: Number(e.target.value) || null })} /></label>
                <label>Epochs <input type="number" min={1} max={500} value={config.epochs} onChange={(e) => setConfig({ ...config, epochs: Number(e.target.value) || 30 })} /></label>
                <label>ML check target <select value={config.target ?? ""} onChange={(e) => setConfig({ ...config, target: e.target.value || null })}><option value="">none</option>{modeled.map((n) => <option key={n}>{n}</option>)}</select></label>
                <button className="primary" onClick={generate} disabled={run?.status === "running"}>Generate</button>
              </div>
            )}
            {run?.status === "running" && <p><progress value={run.progress ?? 0} max={1} /> {run.stage}</p>}
            {run?.status === "failed" && <p className="error" role="alert">Run failed: {run.error}</p>}
          </section>
        </>}
        {report && <>
          <h2 className="big">Fidelity &amp; audit report {STATIC && <small>{recorded[pick].label} · {recorded[pick].seconds} s on a laptop CPU</small>}</h2>
          <ReportView r={report} sample={STATIC ? recorded[pick].sample : undefined} links={STATIC ? { html: `./data/report-${recorded[pick].slug}.html` } : blobs ?? { html: "#" }} />
        </>}
      </main>
    </div>
  );
}
