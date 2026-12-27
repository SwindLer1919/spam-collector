export function LabelBadge({ label, large = false }) {
  if (!label) return <span className="badge badge-none">—</span>;
  return (
    <span className={`badge badge-${label} ${large ? "badge-lg" : ""}`}>
      {label === "spam" ? "SPAM" : "NORMAL"}
    </span>
  );
}

export function ProbabilityBar({ value }) {
  const pct = Math.round(value * 1000) / 10;
  return (
    <div className="prob">
      <div className="prob-labels">
        <span>Spam olasılığı</span>
        <b className="mono">{pct}%</b>
      </div>
      <div className="prob-track">
        <div className={`prob-fill ${value >= 0.5 ? "is-spam" : "is-ham"}`} style={{ width: `${pct}%` }} />
        <div className="prob-threshold" title="Eşik: %50" />
      </div>
    </div>
  );
}

export function formatDate(iso) {
  if (!iso) return "";
  return new Date(iso).toLocaleString("tr-TR", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export const CATEGORIES = {
  banka: "Banka / hesap",
  kargo: "Sahte kargo",
  resmi: "Resmî kurum / borç",
  bahis: "Bahis / kumar",
  yatirim: "Yatırım / iş vaadi",
  odul: "Ödül / çekiliş",
  kampanya: "Reklam / kampanya",
  diger: "Diğer",
};

export function LinkWarnings({ links = [] }) {
  const risky = links.filter((l) => l.warnings.length > 0);
  if (risky.length === 0) return null;
  return (
    <ul className="links">
      {risky.map((l) => (
        <li key={l.url} className={l.risk === "yüksek" ? "link-high" : "link-mid"}>
          <b className="mono">{l.domain || l.url}</b>
          <span className="small">
            {l.risk === "yüksek" ? "⚠ Riskli" : "Dikkat"}: {l.warnings.join(" · ")}
          </span>
        </li>
      ))}
    </ul>
  );
}
