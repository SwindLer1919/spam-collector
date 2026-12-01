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
