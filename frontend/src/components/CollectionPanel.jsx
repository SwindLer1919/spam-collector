import { useCallback, useEffect, useState } from "react";
import { api } from "../api.js";
import { formatDate, LabelBadge } from "./ui.jsx";

const FILTERS = [
  { id: "all", label: "Tümü", params: {} },
  { id: "spam", label: "Spam", params: { label: "spam" } },
  { id: "ham", label: "Normal", params: { label: "ham" } },
  { id: "unlabeled", label: "Onay bekleyen", params: { labeled: false } },
  { id: "labeled", label: "Etiketli", params: { labeled: true } },
];
const PAGE = 20;

export default function CollectionPanel({ notify }) {
  const [filter, setFilter] = useState("all");
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const [data, setData] = useState({ items: [], total: 0 });
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const params = FILTERS.find((f) => f.id === filter).params;
      const [list, s] = await Promise.all([
        api.messages({ ...params, q: query, limit: PAGE, offset: page * PAGE }),
        api.stats(),
      ]);
      setStats(s);
      // silme ya da etiketleme bu sayfayı boşalttıysa son dolu sayfaya dön
      const lastPage = Math.max(0, Math.ceil(list.total / PAGE) - 1);
      if (page > lastPage) {
        setPage(lastPage);
        return;
      }
      setData(list);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoading(false);
    }
  }, [filter, query, page, notify]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    const t = setTimeout(() => {
      setPage(0);
      setQuery(q.trim());
    }, 300);
    return () => clearTimeout(t);
  }, [q]);

  const label = async (id, value) => {
    try {
      await api.feedback(id, value);
      load();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  const remove = async (id) => {
    try {
      await api.remove(id);
      notify("Mesaj silindi.", "ok");
      load();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  const pages = Math.max(1, Math.ceil(data.total / PAGE));

  return (
    <section className="stack">
      {stats && (
        <div className="stats">
          <Stat value={stats.total} label="Toplanan mesaj" />
          <Stat value={stats.spam} label="Spam" tone="spam" />
          <Stat value={stats.ham} label="Normal" tone="ham" />
          <Stat value={stats.labeled} label="Etiketli (eğitimde kullanılır)" />
          <Stat value={stats.corrections} label="Düzeltilen tahmin" />
        </div>
      )}

      <ReportForm notify={notify} onAdded={load} />

      <div className="card">
        <div className="card-head wrap">
          <div className="filters">
            {FILTERS.map((f) => (
              <button
                key={f.id}
                className={filter === f.id ? "chip on" : "chip"}
                onClick={() => {
                  setFilter(f.id);
                  setPage(0);
                }}
              >
                {f.label}
              </button>
            ))}
          </div>
          <input
            className="search"
            type="search"
            placeholder="Metinde ara…"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        </div>

        {loading && data.items.length === 0 ? (
          <p className="muted pad">Yükleniyor…</p>
        ) : data.items.length === 0 ? (
          <p className="muted pad">Bu filtrede mesaj yok.</p>
        ) : (
          <ul className="msg-list">
            {data.items.map((m) => (
              <MessageRow key={m.id} m={m} onLabel={label} onDelete={remove} />
            ))}
          </ul>
        )}

        {data.total > PAGE && (
          <div className="row between pager">
            <button className="ghost" disabled={page === 0} onClick={() => setPage(page - 1)}>
              ← Önceki
            </button>
            <span className="muted small">
              {page + 1} / {pages} · {data.total} mesaj
            </span>
            <button
              className="ghost"
              disabled={page + 1 >= pages}
              onClick={() => setPage(page + 1)}
            >
              Sonraki →
            </button>
          </div>
        )}
      </div>
    </section>
  );
}

function Stat({ value, label, tone }) {
  return (
    <div className={`stat ${tone ? `stat-${tone}` : ""}`}>
      <b>{value.toLocaleString("tr-TR")}</b>
      <span>{label}</span>
    </div>
  );
}

function MessageRow({ m, onLabel, onDelete }) {
  const effective = m.user_label ?? m.predicted_label;
  const corrected = m.user_label && m.predicted_label && m.user_label !== m.predicted_label;
  return (
    <li className="msg">
      <div className="msg-main">
        <div className="msg-meta">
          <LabelBadge label={effective} />
          {m.user_label ? (
            <span className={`tag ${corrected ? "tag-warn" : "tag-ok"}`}>
              {corrected ? "düzeltildi" : "onaylandı"}
            </span>
          ) : (
            <span className="tag">tahmin</span>
          )}
          {m.source === "report" && <span className="tag">bildirildi</span>}
          {m.spam_probability != null && (
            <span className="mono small muted">{(m.spam_probability * 100).toFixed(0)}%</span>
          )}
          <span className="small muted">{formatDate(m.created_at)}</span>
        </div>
        <p className="msg-text">{m.text}</p>
      </div>
      <div className="msg-actions">
        <button
          className={m.user_label === "spam" ? "mini on-spam" : "mini"}
          onClick={() => onLabel(m.id, "spam")}
          title="Spam olarak etiketle"
        >
          Spam
        </button>
        <button
          className={m.user_label === "ham" ? "mini on-ham" : "mini"}
          onClick={() => onLabel(m.id, "ham")}
          title="Normal olarak etiketle"
        >
          Normal
        </button>
        <button className="mini danger" onClick={() => onDelete(m.id)} title="Sil">
          ✕
        </button>
      </div>
    </li>
  );
}

function ReportForm({ notify, onAdded }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [label, setLabel] = useState("spam");
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    if (!text.trim()) return;
    setBusy(true);
    try {
      await api.report(text, label);
      setText("");
      setOpen(false);
      notify("Mesaj koleksiyona eklendi.", "ok");
      onAdded();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  };

  if (!open) {
    return (
      <button className="report-toggle" onClick={() => setOpen(true)}>
        + Aldığın bir mesajı etiketleyerek ekle
      </button>
    );
  }
  return (
    <form className="card report" onSubmit={submit}>
      <textarea
        rows={3}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Mesaj metni…"
        maxLength={5000}
        autoFocus
      />
      <div className="row between">
        <div className="segmented">
          <button type="button" className={label === "spam" ? "on" : ""} onClick={() => setLabel("spam")}>
            Spam
          </button>
          <button type="button" className={label === "ham" ? "on" : ""} onClick={() => setLabel("ham")}>
            Normal
          </button>
        </div>
        <div className="row gap">
          <button type="button" className="ghost" onClick={() => setOpen(false)}>
            Vazgeç
          </button>
          <button className="primary" disabled={busy || !text.trim()}>
            Ekle
          </button>
        </div>
      </div>
    </form>
  );
}
