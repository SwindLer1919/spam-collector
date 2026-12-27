import { useState } from "react";
import { api } from "../api.js";
import { CATEGORIES, LabelBadge, LinkWarnings, ProbabilityBar } from "./ui.jsx";

const EXAMPLES = [
  "WINNER!! You have won a £1000 cash prize. Call 09061701461 now to claim!",
  "Tebrikler! 5000 TL hediye çeki kazandınız. Hemen tıklayın: bit.ly/odul2026",
  "Hey, are we still on for lunch tomorrow?",
  "Akşam 7'de annemlerde buluşalım mı?",
];

export default function ClassifyPanel({ notify }) {
  const [mode, setMode] = useState("single");
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [batch, setBatch] = useState(null);

  const submit = async (e) => {
    e?.preventDefault();
    if (!text.trim()) return;
    setLoading(true);
    try {
      if (mode === "single") {
        setResult(await api.classify(text));
      } else {
        const lines = text.split("\n").filter((l) => l.trim());
        setBatch(await api.classifyBatch(lines));
      }
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoading(false);
    }
  };

  const onKey = (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit();
  };

  return (
    <section className="grid-2">
      <form className="card" onSubmit={submit}>
        <div className="card-head">
          <h2>Mesaj</h2>
          <div className="segmented">
            <button
              type="button"
              className={mode === "single" ? "on" : ""}
              onClick={() => setMode("single")}
            >
              Tek
            </button>
            <button
              type="button"
              className={mode === "batch" ? "on" : ""}
              onClick={() => setMode("batch")}
            >
              Toplu
            </button>
          </div>
        </div>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKey}
          rows={mode === "batch" ? 10 : 6}
          maxLength={mode === "batch" ? 100000 : 5000}
          placeholder={
            mode === "batch"
              ? "Her satıra bir mesaj yazın (en fazla 100)…"
              : "Şüphelendiğiniz SMS veya e-posta metnini yapıştırın…"
          }
        />
        <div className="row between">
          <span className="muted small">
            {mode === "single"
              ? `${text.length}/5000 · Ctrl/⌘+Enter`
              : `${text.split("\n").filter((l) => l.trim()).length} mesaj`}
          </span>
          <button className="primary" disabled={loading || !text.trim()}>
            {loading ? "Analiz ediliyor…" : "Sınıflandır"}
          </button>
        </div>
        {mode === "single" && (
          <div className="examples">
            <span className="muted small">Örnekler:</span>
            {EXAMPLES.map((ex) => (
              <button type="button" key={ex} className="chip" onClick={() => setText(ex)}>
                {ex.length > 42 ? ex.slice(0, 42) + "…" : ex}
              </button>
            ))}
          </div>
        )}
      </form>

      <div className="card">
        {mode === "single" ? (
          result ? (
            <ResultView key={result.id ?? result.text} result={result} notify={notify} />
          ) : (
            <Empty />
          )
        ) : batch ? (
          <BatchView batch={batch} />
        ) : (
          <Empty />
        )}
      </div>
    </section>
  );
}

function Empty() {
  return (
    <div className="empty">
      <div className="empty-mark">◇</div>
      <p>Sonuç burada görünecek.</p>
      <p className="muted small">Her kontrol koleksiyona kaydedilir. Yanlış tahminleri düzeltirsen model yeniden eğitimde bunlardan öğrenir.</p>
    </div>
  );
}

function ResultView({ result, notify }) {
  const [sent, setSent] = useState(null);

  const sendFeedback = async (label) => {
    if (!result.id) return;
    try {
      await api.feedback(result.id, label);
      setSent(label);
      notify(label === result.label ? "Teşekkürler, onaylandı." : "Düzeltme kaydedildi.", "ok");
    } catch (err) {
      notify(err.message, "error");
    }
  };

  const spamTerms = result.keywords.filter((k) => k.weight > 0);
  const hamTerms = result.keywords.filter((k) => k.weight < 0);

  return (
    <div className={`result result-${result.label}`} key={result.id}>
      <div className="result-head">
        <LabelBadge label={result.label} large />
        <span className="muted small">
          {result.category && `${CATEGORIES[result.category]} · `}Güven: {result.confidence_level}
        </span>
      </div>
      <ProbabilityBar value={result.spam_probability} />
      <blockquote>{result.text}</blockquote>
      <LinkWarnings links={result.links} />

      {result.keywords.length > 0 && (
        <div className="terms">
          <h3>Kararı etkileyen ifadeler</h3>
          <div className="term-list">
            {spamTerms.map((k) => (
              <span key={k.term} className="term term-spam" title={`+${k.weight}`}>
                {prettyTerm(k.term)}
              </span>
            ))}
            {hamTerms.map((k) => (
              <span key={k.term} className="term term-ham" title={`${k.weight}`}>
                {prettyTerm(k.term)}
              </span>
            ))}
          </div>
        </div>
      )}

      {result.id && (
        <div className="feedback">
          <span className="small">Tahmin doğru mu?</span>
          <button
            className={sent === result.label ? "ghost on" : "ghost"}
            onClick={() => sendFeedback(result.label)}
            disabled={!!sent}
          >
            ✓ Doğru
          </button>
          <button
            className={sent && sent !== result.label ? "ghost on" : "ghost"}
            onClick={() => sendFeedback(result.label === "spam" ? "ham" : "spam")}
            disabled={!!sent}
          >
            ✗ Aslında {result.label === "spam" ? "normal" : "spam"}
          </button>
        </div>
      )}
    </div>
  );
}

function BatchView({ batch }) {
  return (
    <div>
      <div className="row gap">
        <div className="mini-stat">
          <b>{batch.total}</b>
          <span>mesaj</span>
        </div>
        <div className="mini-stat spam">
          <b>{batch.spam_count}</b>
          <span>spam</span>
        </div>
        <div className="mini-stat ham">
          <b>{batch.ham_count}</b>
          <span>normal</span>
        </div>
      </div>
      <ul className="batch-list">
        {batch.results.map((r, i) => (
          <li key={r.id ?? i}>
            <LabelBadge label={r.label} />
            <span className="batch-text">{r.text}</span>
            <span className="mono small">{(r.spam_probability * 100).toFixed(0)}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

const TOKEN_NAMES = {
  urltoken: "🔗 bağlantı",
  phonetoken: "☎ telefon no",
  moneytoken: "💰 para tutarı",
  numtoken: "# sayı",
  emailtoken: "✉ e-posta",
};

function prettyTerm(term) {
  return term
    .split(" ")
    .map((w) => TOKEN_NAMES[w] ?? w)
    .join(" ");
}
