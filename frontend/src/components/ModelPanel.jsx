import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { formatDate } from "./ui.jsx";

const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

export default function ModelPanel({ notify }) {
  const [info, setInfo] = useState(null);
  const poll = useRef(null);

  const load = useCallback(async () => {
    try {
      const data = await api.model();
      setInfo(data);
      return data;
    } catch (err) {
      notify(err.message, "error");
    }
  }, [notify]);

  useEffect(() => {
    load();
    return () => clearInterval(poll.current);
  }, [load]);

  const startPolling = () => {
    clearInterval(poll.current);
    poll.current = setInterval(async () => {
      const data = await load();
      const st = data?.training?.status;
      if (st && st !== "running") {
        clearInterval(poll.current);
        if (st === "done") notify("Model yeniden eğitildi ve yüklendi.", "ok");
        if (st === "failed") notify(`Eğitim başarısız: ${data.training.error}`, "error");
      }
    }, 1500);
  };

  const retrain = async () => {
    try {
      await api.retrain();
      setInfo((i) => ({ ...i, training: { status: "running" } }));
      startPolling();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  if (!info) return <p className="muted pad">Yükleniyor…</p>;
  const m = info.metadata ?? {};
  const t = m.test_metrics ?? {};
  const cm = t.confusion_matrix;
  const running = info.training?.status === "running";

  return (
    <section className="stack">
      <div className="card">
        <div className="card-head">
          <div>
            <h2>{m.model_name ?? "Model yüklü değil"}</h2>
            {m.trained_at && (
              <p className="muted small">
                {formatDate(m.trained_at)} tarihinde {m.n_samples?.toLocaleString("tr-TR")} mesajla
                eğitildi ({m.n_spam} spam · {m.n_collected} tanesi koleksiyondan)
              </p>
            )}
          </div>
          <button className="primary" onClick={retrain} disabled={running}>
            {running ? "Eğitiliyor…" : "Koleksiyonla yeniden eğit"}
          </button>
        </div>

        <div className="stats">
          <Metric label="Doğruluk" value={pct(t.accuracy)} />
          <Metric label="Kesinlik (precision)" value={pct(t.precision)} hint="Spam dediklerinin ne kadarı gerçekten spam" />
          <Metric label="Duyarlılık (recall)" value={pct(t.recall)} hint="Gerçek spamlerin ne kadarı yakalandı" />
          <Metric label="F1" value={pct(t.f1)} />
        </div>

        {cm && (
          <div className="cm">
            <h3>Karışıklık matrisi (test seti)</h3>
            <table>
              <thead>
                <tr>
                  <th></th>
                  <th>Tahmin: normal</th>
                  <th>Tahmin: spam</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th>Gerçek: normal</th>
                  <td className="good">{cm.tn}</td>
                  <td className="bad">{cm.fp}</td>
                </tr>
                <tr>
                  <th>Gerçek: spam</th>
                  <td className="bad">{cm.fn}</td>
                  <td className="good">{cm.tp}</td>
                </tr>
              </tbody>
            </table>
          </div>
        )}
      </div>

      {m.comparison && (
        <div className="card">
          <h2>Model karşılaştırması</h2>
          <p className="muted small">
            Hepsi aynı özelliklerle (kelime + karakter TF-IDF) eğitilip %20'lik test setinde ölçüldü. En yüksek F1 kazanır.
          </p>
          <table className="compare">
            <thead>
              <tr>
                <th>Model</th>
                <th>Doğruluk</th>
                <th>Kesinlik</th>
                <th>Duyarlılık</th>
                <th>F1</th>
                <th>Süre</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(m.comparison)
                .sort((a, b) => b[1].f1 - a[1].f1)
                .map(([name, r]) => (
                  <tr key={name} className={name === m.model_name ? "winner" : ""}>
                    <td>{name}</td>
                    <td className="mono">{pct(r.accuracy)}</td>
                    <td className="mono">{pct(r.precision)}</td>
                    <td className="mono">{pct(r.recall)}</td>
                    <td className="mono">
                      <span className="f1-bar" style={{ "--w": `${r.f1 * 100}%` }}>
                        {pct(r.f1)}
                      </span>
                    </td>
                    <td className="mono muted">{r.train_seconds}s</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function Metric({ label, value, hint }) {
  return (
    <div className="stat" title={hint}>
      <b>{value}</b>
      <span>{label}</span>
    </div>
  );
}
