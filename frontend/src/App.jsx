import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import ClassifyPanel from "./components/ClassifyPanel.jsx";
import CollectionPanel from "./components/CollectionPanel.jsx";
import ModelPanel from "./components/ModelPanel.jsx";
import TrendsPanel from "./components/TrendsPanel.jsx";

const TABS = [
  { id: "classify", label: "Kontrol et" },
  { id: "collection", label: "Koleksiyon" },
  { id: "trends", label: "İstatistik" },
  { id: "model", label: "Model" },
];

export default function App() {
  const [tab, setTab] = useState("classify");
  const [health, setHealth] = useState(null);
  const [toast, setToast] = useState(null);

  const notify = useCallback((message, kind = "info") => {
    setToast({ message, kind, key: Date.now() });
  }, []);

  useEffect(() => {
    api
      .health()
      .then(setHealth)
      .catch(() => setHealth({ status: "down" }));
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 3200);
    return () => clearTimeout(t);
  }, [toast]);

  const status = health?.status ?? "loading";
  const statusText = {
    ok: "API hazır",
    degraded: "Model yüklü değil",
    down: "API'ye ulaşılamıyor",
    loading: "Bağlanıyor…",
  }[status];

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden>
            ◆
          </span>
          <div>
            <h1>Spam Collector</h1>
            <p>Mesajları sınıflandır, topla, modeli geliştir.</p>
          </div>
        </div>
        <span className={`status status-${status}`}>
          <i />
          {statusText}
        </span>
      </header>

      <nav className="tabs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={tab === t.id}
            className={tab === t.id ? "active" : ""}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      <main>
        {tab === "classify" && <ClassifyPanel notify={notify} />}
        {tab === "collection" && <CollectionPanel notify={notify} />}
        {tab === "trends" && <TrendsPanel notify={notify} />}
        {tab === "model" && <ModelPanel notify={notify} />}
      </main>

      {toast && (
        <div key={toast.key} className={`toast toast-${toast.kind}`} role="status">
          {toast.message}
        </div>
      )}
    </div>
  );
}
