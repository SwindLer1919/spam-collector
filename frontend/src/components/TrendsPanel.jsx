import { useEffect, useState } from "react";
import { api } from "../api.js";

const RANGES = [
  { weeks: 4, label: "4 hafta" },
  { weeks: 12, label: "12 hafta" },
  { weeks: 26, label: "26 hafta" },
];
const SERIES = [
  { key: "ham", label: "Normal", color: "var(--chart-ham)" },
  { key: "spam", label: "Spam", color: "var(--chart-spam)" },
];
const W = 720;
const H = 200;
const LEFT = 52;
const BOTTOM = 24;
const TOP = 18;

const shortDate = (iso) =>
  new Date(`${iso}T00:00`).toLocaleDateString("tr-TR", { day: "numeric", month: "short" });
const percent = (w) => (w.labeled ? (100 * w.corrections) / w.labeled : null);

export default function TrendsPanel({ notify }) {
  const [range, setRange] = useState(12);
  const [weeks, setWeeks] = useState(null);

  useEffect(() => {
    let current = true;
    api
      .timeline(range)
      .then((d) => current && setWeeks(d))
      .catch((err) => notify(err.message, "error"));
    return () => {
      current = false;
    };
  }, [range, notify]);

  if (!weeks) return <p className="muted pad">Yükleniyor…</p>;
  const empty = weeks.every((w) => w.total === 0);

  return (
    <section className="stack">
      <div className="filters" role="group" aria-label="Zaman aralığı">
        {RANGES.map((r) => (
          <button
            key={r.weeks}
            className={range === r.weeks ? "chip on" : "chip"}
            onClick={() => setRange(r.weeks)}
          >
            {r.label}
          </button>
        ))}
      </div>

      {empty ? (
        <div className="card">
          <p className="muted">Bu aralıkta mesaj yok.</p>
        </div>
      ) : (
        <>
          <div className="card">
            <div className="card-head wrap">
              <h2>Haftalık mesajlar</h2>
              <div className="legend small">
                {SERIES.map((s) => (
                  <span key={s.key}>
                    <i style={{ background: s.color }} />
                    {s.label}
                  </span>
                ))}
              </div>
            </div>
            <Columns
              weeks={weeks}
              series={SERIES}
              name="Haftalık normal ve spam mesaj sayısı"
              describe={(w) => [
                [w.spam, "spam"],
                [w.ham, "normal"],
              ]}
            />
          </div>

          <div className="card">
            <div>
              <h2>Düzeltme oranı</h2>
              <p className="muted small">
                Etiketlediğin mesajların yüzde kaçında modelin tahminini değiştirdin. Düşmesi, modelin
                geliştiğini gösterir.
              </p>
            </div>
            <Columns
              weeks={weeks.map((w) => ({ ...w, rate: percent(w) ?? 0 }))}
              series={[{ key: "rate", color: "var(--muted)" }]}
              max={100}
              unit="%"
              name="Haftalık düzeltme oranı"
              describe={(w) =>
                w.labeled
                  ? [[`%${Math.round(w.rate)}`, `${w.labeled} etiketin ${w.corrections} tanesi`]]
                  : [["—", "etiket yok"]]
              }
            />
          </div>

          <details className="card">
            <summary>Tablo olarak göster</summary>
            <table>
              <thead>
                <tr>
                  <th>Hafta</th>
                  <th>Toplam</th>
                  <th>Spam</th>
                  <th>Normal</th>
                  <th>Etiketlenen</th>
                  <th>Düzeltilen</th>
                </tr>
              </thead>
              <tbody>
                {weeks.map((w) => (
                  <tr key={w.week}>
                    <td>{shortDate(w.week)}</td>
                    <td className="mono">{w.total}</td>
                    <td className="mono">{w.spam}</td>
                    <td className="mono">{w.ham}</td>
                    <td className="mono">{w.labeled}</td>
                    <td className="mono">{w.corrections}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </>
      )}
    </section>
  );
}

function niceMax(value) {
  if (value <= 4) return 4;
  const step = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 4, 6, 8, 10].map((m) => m * step).find((m) => m >= value);
}

// Üst köşeleri yuvarlak, tabana oturan sütun
function columnPath(x, y, w, h, round) {
  const r = round ? Math.min(4, h, w / 2) : 0;
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

function Columns({ weeks, series, max, unit = "", name, describe }) {
  const [active, setActive] = useState(null);
  const top = max ?? niceMax(Math.max(...weeks.map((w) => series.reduce((s, x) => s + w[x.key], 0))));
  const scale = (H - TOP - BOTTOM) / top;
  const slot = (W - LEFT) / weeks.length;
  const width = Math.min(24, slot * 0.6);
  const every = Math.ceil(weeks.length / 7);
  const base = H - BOTTOM;

  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label={name}>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line className="grid" x1={LEFT} x2={W} y1={base - f * top * scale} y2={base - f * top * scale} />
            <text className="tick" x={LEFT - 8} y={base - f * top * scale + 4} textAnchor="end">
              {unit}
              {(f * top).toLocaleString("tr-TR")}
            </text>
          </g>
        ))}
        {weeks.map((w, i) => {
          const x = LEFT + slot * i + (slot - width) / 2;
          const present = series.filter((s) => w[s.key] > 0);
          let y = base;
          return (
            <g
              key={w.week}
              tabIndex={0}
              role="img"
              aria-label={`${shortDate(w.week)} haftası: ${describe(w)
                .map((d) => d.join(" "))
                .join(", ")}`}
              className={active === i ? "col on" : "col"}
              onPointerEnter={() => setActive(i)}
              onPointerLeave={() => setActive(null)}
              onFocus={() => setActive(i)}
              onBlur={() => setActive(null)}
            >
              <rect x={LEFT + slot * i} y={0} width={slot} height={H} fill="transparent" />
              {present.map((s, k) => {
                const full = w[s.key] * scale;
                y -= full;
                const h = Math.max(1, full - (k > 0 ? 2 : 0)); // parçalar arasında 2px boşluk
                return (
                  <path
                    key={s.key}
                    d={columnPath(x, y, width, h, k === present.length - 1)}
                    fill={s.color}
                  />
                );
              })}
              {(weeks.length - 1 - i) % every === 0 && (
                <text className="tick" x={x + width / 2} y={H - 6} textAnchor="middle">
                  {shortDate(w.week)}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      {active !== null && weeks[active] && (
        <div
          className="tip small"
          style={{
            left: `${((LEFT + slot * (active + 0.5)) / W) * 100}%`,
            transform: `translateX(${active > weeks.length / 2 ? "-100%" : "0"})`,
          }}
        >
          <span className="muted">{shortDate(weeks[active].week)} haftası</span>
          {describe(weeks[active]).map(([value, label]) => (
            <span key={label}>
              <b>{value}</b> {label}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
