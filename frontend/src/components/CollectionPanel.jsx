import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import SyncBar from "./SyncBar.jsx";
import { CATEGORIES, formatDate, LabelBadge, LinkWarnings } from "./ui.jsx";

const FILTERS = [
  { id: "all", label: "Tümü", params: {} },
  { id: "spam", label: "Spam", params: { label: "spam" } },
  { id: "ham", label: "Normal", params: { label: "ham" } },
  { id: "uncertain", label: "Emin değilim", params: { uncertain: true } },
  { id: "unlabeled", label: "Onay bekleyen", params: { labeled: false } },
  { id: "labeled", label: "Etiketli", params: { labeled: true } },
];
const PAGE = 20;
const SOURCES = {
  report: "bildirildi",
  imessage: "SMS",
  gmail: "e-posta",
  telegram: "Telegram",
  import: "CSV",
};

export default function CollectionPanel({ notify }) {
  const [filter, setFilter] = useState("all");
  const [category, setCategory] = useState("");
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
        api.messages({ ...params, category, q: query, limit: PAGE, offset: page * PAGE }),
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
  }, [filter, category, query, page, notify]);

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

  const label = async (id, value, kind) => {
    try {
      await api.feedback(id, value, kind);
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

      <SyncBar notify={notify} onNew={load} />

      <div className="row gap wrap">
        <ReportForm notify={notify} onAdded={load} />
        <CsvButtons notify={notify} onImported={load} />
      </div>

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
                {f.id === "uncertain" && stats?.uncertain > 0 && ` (${stats.uncertain})`}
              </button>
            ))}
          </div>
          <select
            className="select"
            aria-label="Spam türü"
            value={category}
            onChange={(e) => {
              setCategory(e.target.value);
              setPage(0);
            }}
          >
            <option value="">Tüm türler</option>
            {Object.entries(CATEGORIES).map(([id, name]) => (
              <option key={id} value={id}>
                {name}
              </option>
            ))}
          </select>
          <input
            className="search"
            type="search"
            placeholder="Metinde ara…"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        </div>

        {filter === "uncertain" && (
          <p className="muted small">
            Modelin en kararsız kaldığı mesajlar önce gelir. Bunları etiketlemek modeli en hızlı
            geliştirir.
          </p>
        )}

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
          {SOURCES[m.source] && <span className="tag">{SOURCES[m.source]}</span>}
          {effective === "spam" && (
            <select
              className="select select-mini"
              aria-label="Spam türü"
              value={m.category ?? "diger"}
              onChange={(e) => onLabel(m.id, "spam", e.target.value)}
            >
              {Object.entries(CATEGORIES).map(([id, name]) => (
                <option key={id} value={id}>
                  {name}
                </option>
              ))}
            </select>
          )}
          {m.spam_probability != null && (
            <span className="mono small muted">{(m.spam_probability * 100).toFixed(0)}%</span>
          )}
          <span className="small muted">{formatDate(m.received_at ?? m.created_at)}</span>
        </div>
        {m.sender && <p className="small muted">{m.sender}</p>}
        <p className="msg-text">{m.text}</p>
        <LinkWarnings links={m.links} />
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

function CsvButtons({ notify, onImported }) {
  const input = useRef(null);
  const [busy, setBusy] = useState(false);

  const upload = async (e) => {
    const file = e.target.files[0];
    e.target.value = ""; // aynı dosya yeniden seçilebilsin
    if (!file) return;
    setBusy(true);
    try {
      const r = await api.importCsv(await file.text());
      notify(`${r.added} eklendi, ${r.updated} etiketlendi, ${r.skipped} atlandı.`, "ok");
      onImported();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <input ref={input} type="file" accept=".csv,.tsv,text/csv" hidden onChange={upload} />
      <button
        className="ghost"
        disabled={busy}
        onClick={() => input.current.click()}
        title="“mesaj” ve isteğe bağlı “etiket” (spam / normal) sütunları olan bir dosya"
      >
        {busy ? "Yükleniyor…" : "CSV yükle"}
      </button>
      <a className="ghost" href={api.exportUrl} download>
        CSV indir
      </a>
    </>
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
