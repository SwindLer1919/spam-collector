import { useCallback, useEffect, useState } from "react";
import { api } from "../api.js";
import { formatDate } from "./ui.jsx";

const TEST_SETS = [
  { id: "tr", label: "Türkçe SMS", hint: "Eğitimde kullanılmayan gerçek Türkçe mesajlar" },
  {
    id: "tr_daily",
    label: "Türkçe günlük",
    hint: "Banka, kargo, randevu ve güncel dolandırıcılık mesajları; elle yazılmış küçük bir liste",
  },
  { id: "en", label: "İngilizce SMS", hint: "Eğitimde kullanılmayan UCI mesajları" },
];

const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

export default function ModelPanel({ notify }) {
  const [info, setInfo] = useState(null);
  const [versions, setVersions] = useState([]);

  const load = useCallback(async () => {
    try {
      const [data, list] = await Promise.all([api.model(), api.versions()]);
      setInfo(data);
      setVersions(list);
      return data;
    } catch (err) {
      notify(err.message, "error");
    }
  }, [notify]);

  useEffect(() => {
    load();
  }, [load]);

  // Sekme eğitim sürerken yeniden açılsa da takip devam eder.
  const running = info?.training?.status === "running";
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(async () => {
      const data = await load();
      const st = data?.training?.status;
      if (st === "done") notify("Model yeniden eğitildi ve yüklendi.", "ok");
      if (st === "rejected") {
        const { f1, previous_f1 } = data.training;
        notify(`Yeni model daha kötü çıktı (F1 ${pct(f1)} < ${pct(previous_f1)}), eskisi kullanımda.`);
      }
      if (st === "failed") notify(`Eğitim başarısız: ${data.training.error}`, "error");
    }, 1500);
    return () => clearInterval(timer);
  }, [running, load, notify]);

  const retrain = async () => {
    try {
      await api.retrain();
      setInfo((i) => ({ ...i, training: { status: "running" } }));
    } catch (err) {
      notify(err.message, "error");
    }
  };

  const activate = async (version) => {
    try {
      await api.activate(version);
      notify("Seçilen model kullanıma alındı.", "ok");
      load();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  if (!info) return <p className="muted pad">Yükleniyor…</p>;
  const m = info.metadata ?? {};
  const t = m.test_metrics ?? {};
  const cm = t.confusion_matrix;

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

        {info.needs_retrain && (
          <p className="notice small">
            ⚠ Bu model uygulamanın eski bir sürümüyle eğitilmiş, tahminleri yanıltıcı olabilir.
            Yeniden eğitin.
          </p>
        )}

        <div className="stats">
          <Metric label="Doğruluk" value={pct(t.accuracy)} />
          <Metric label="Kesinlik (precision)" value={pct(t.precision)} hint="Spam dediklerinin ne kadarı gerçekten spam" />
          <Metric label="Duyarlılık (recall)" value={pct(t.recall)} hint="Gerçek spamlerin ne kadarı yakalandı" />
          <Metric label="F1" value={pct(t.f1)} />
        </div>

        {m.test_sets && (
          <div>
            <h3>Dile göre başarı</h3>
            <table>
              <thead>
                <tr>
                  <th>Test seti</th>
                  <th>Mesaj</th>
                  <th>Kesinlik</th>
                  <th>Duyarlılık</th>
                  <th>F1</th>
                </tr>
              </thead>
              <tbody>
                {TEST_SETS.filter((s) => m.test_sets[s.id]).map((s) => {
                  const r = m.test_sets[s.id];
                  const count = Object.values(r.confusion_matrix).reduce((a, b) => a + b, 0);
                  return (
                    <tr key={s.id}>
                      <td>
                        {s.label}
                        <p className="muted small">{s.hint}</p>
                      </td>
                      <td className="mono">{count}</td>
                      <td className="mono">{pct(r.precision)}</td>
                      <td className="mono">{pct(r.recall)}</td>
                      <td className="mono">{pct(r.f1)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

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
            Hepsi aynı özelliklerle (kelime + karakter TF-IDF) eğitilip aynı test setinde ölçüldü. En yüksek F1 kazanır.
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

      {versions.length > 0 && (
        <div className="card">
          <div>
            <h2>Model geçmişi</h2>
            <p className="muted small">
              Son 10 model saklanır. Yeni model belirgin biçimde kötüyse kendiliğinden devreye alınmaz.
            </p>
          </div>
          <table>
            <thead>
              <tr>
                <th>Tarih</th>
                <th>Model</th>
                <th>Mesaj</th>
                <th>F1</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {versions.map((v) => (
                <tr key={v.version}>
                  <td>{formatDate(v.trained_at)}</td>
                  <td>{v.model_name}</td>
                  <td className="mono">
                    {v.n_samples.toLocaleString("tr-TR")} ({v.n_collected} senden)
                  </td>
                  <td className="mono">{pct(v.f1)}</td>
                  <td>
                    {v.active ? (
                      <span className="tag tag-ok">kullanımda</span>
                    ) : v.compatible ? (
                      <button className="mini" disabled={running} onClick={() => activate(v.version)}>
                        Buna dön
                      </button>
                    ) : (
                      <span className="tag">uyumsuz</span>
                    )}
                  </td>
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
