import { useState } from "react";

export interface Hist { labels: string[]; real: number[]; synthetic: number[] }
const pc = (v: number) => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;

/** Real vs synthetic shares on common bins: two thin bars per bin, a readout on hover/focus, and a table view. */
export function Histogram({ title, note, h }: { title: string; note: string; h: Hist }) {
  const [at, setAt] = useState<number | null>(null);
  const W = 300, H = 96, n = h.labels.length, band = W / n, bar = Math.min(10, band / 2 - 1.5);
  const top = Math.max(...h.real, ...h.synthetic, 1e-9);
  const path = (x: number, v: number) => {                       // rounded data-end, square at the baseline
    const y = H - Math.max((v / top) * (H - 4), v > 0 ? 1 : 0), r = Math.min(2.5, bar / 2, H - y);
    return `M${x},${H} V${y + r} Q${x},${y} ${x + r},${y} H${x + bar - r} Q${x + bar},${y} ${x + bar},${y + r} V${H} Z`;
  };
  return (
    <figure className="card">
      <figcaption><b>{title}</b> <span className="dim">{note}</span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}: real versus synthetic distribution`} onMouseLeave={() => setAt(null)}>
        <line x1="0" x2={W} y1={H - 0.5} y2={H - 0.5} className="axis" />
        {h.labels.map((label, i) => {
          const x = i * band + band / 2;
          return (
            <g key={i} tabIndex={0} onMouseEnter={() => setAt(i)} onFocus={() => setAt(i)} aria-label={`${label}: real ${pc(h.real[i])}, synthetic ${pc(h.synthetic[i])}`}>
              <rect x={i * band} y="0" width={band} height={H} className={at === i ? "hit on" : "hit"} />
              <path d={path(x - bar - 1, h.real[i])} className="s-real" />
              <path d={path(x + 1, h.synthetic[i])} className="s-syn" />
            </g>
          );
        })}
      </svg>
      <p className="readout">{at === null ? <span className="dim">Hover a bar for values</span> : <><b>{h.labels[at]}</b> · real {pc(h.real[at])} · synthetic {pc(h.synthetic[at])}</>}</p>
      <details><summary>Table</summary>
        <table><thead><tr><th>Bin</th><th className="num">Real</th><th className="num">Synthetic</th></tr></thead>
          <tbody>{h.labels.map((l, i) => <tr key={i}><td>{l}</td><td className="num">{pc(h.real[i])}</td><td className="num">{pc(h.synthetic[i])}</td></tr>)}</tbody></table>
      </details>
    </figure>
  );
}

/** Square matrix. Sequential: one hue, light to dark. Diverging: two poles around a neutral grey midpoint. */
export function Heatmap({ title, note, columns, matrix, diverging = false, scale = 1 }: { title: string; note?: string; columns: string[]; matrix: number[][]; diverging?: boolean; scale?: number }) {
  const [at, setAt] = useState<[number, number] | null>(null);
  const n = columns.length, cell = 16;
  return (
    <figure className="card">
      <figcaption><b>{title}</b> {note && <span className="dim">{note}</span>}</figcaption>
      <svg viewBox={`0 0 ${n * cell} ${n * cell}`} role="img" aria-label={title} onMouseLeave={() => setAt(null)} className="heat">
        {matrix.map((row, i) => row.map((v, j) => {
          const a = Math.min(Math.abs(v * scale), 1);
          return <rect key={`${i}-${j}`} x={j * cell} y={i * cell} width={cell - 2} height={cell - 2} rx="2" onMouseEnter={() => setAt([i, j])}
                       style={{ fill: `color-mix(in oklab, var(${diverging ? (v < 0 ? "--neg" : "--pos") : "--seq"}) ${Math.round(a * 100)}%, var(${diverging ? "--mid" : "--seq-0"}))` }} />;
        }))}
      </svg>
      <p className="readout">{at === null ? <span className="dim">Hover a cell for the pair</span> : <><b>{columns[at[0]]} × {columns[at[1]]}</b> · {matrix[at[0]][at[1]].toFixed(2)}</>}</p>
    </figure>
  );
}
