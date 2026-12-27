import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { formatDate } from "./ui.jsx";

export default function SyncBar({ notify, onNew }) {
  const [sources, setSources] = useState(null);
  const [busy, setBusy] = useState(false);
  const known = useRef(null);

  const load = useCallback(async () => {
    const list = await api.sync();
    const total = list.reduce((sum, s) => sum + s.total, 0);
    if (known.current !== null && total > known.current) onNew();
    known.current = total;
    setSources(list);
  }, [onNew]);

  useEffect(() => {
    // arka planda gelen mesajlar sayfa yenilenmeden görünsün
    load().catch(() => {});
    const timer = setInterval(() => load().catch(() => {}), 15000);
    return () => clearInterval(timer);
  }, [load]);

  const run = async () => {
    setBusy(true);
    try {
      const { added } = await api.runSync();
      notify(added ? `${added} yeni mesaj geldi.` : "Yeni mesaj yok.", "ok");
      await load();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  };

  if (!sources) return null;
  const active = sources.filter((s) => s.enabled);
  return (
    <div className="card sync">
      <div className="row between gap wrap">
        <div>
          <h2>Otomatik toplama</h2>
          {active.length === 0 && (
            <p className="muted small">
              Kapalı. SMS ve e-postaların kendiliğinden gelmesi için README’deki “Otomatik toplama”
              adımlarını izleyin.
            </p>
          )}
        </div>
        {active.length > 0 && (
          <button className="ghost" onClick={run} disabled={busy}>
            {busy ? "Kontrol ediliyor…" : "Şimdi kontrol et"}
          </button>
        )}
      </div>
      {active.map((s) => (
        <div key={s.name} className="small">
          <b>{s.title}</b>{" "}
          <span className="muted">
            {s.total} mesaj ·{" "}
            {s.last_sync ? `son kontrol ${formatDate(s.last_sync)}` : "henüz kontrol edilmedi"}
          </span>
          {s.last_error && <p className="sync-error">⚠ {s.last_error}</p>}
        </div>
      ))}
    </div>
  );
}
