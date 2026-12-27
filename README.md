# Spam Collector

[![CI](https://github.com/SwindLer1919/spam-collector/actions/workflows/ci.yml/badge.svg)](https://github.com/SwindLer1919/spam-collector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/react-19-61DAFB?logo=react&logoColor=black)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

SMS ve e-posta metinlerini spam ya da normal olarak sınıflandıran bir web uygulaması. iPhone SMS'lerini ve Gmail'i kendiliğinden kontrol eder, her mesajı kaydeder, yanlış tahminleri kullanıcının düzeltmesine izin verir ve bu düzeltmelerle modeli yeniden eğitir. Yani zamanla kendi topladığı veriden öğrenir.

![Sınıflandırma ekranı](docs/classify.png)

## Özellikler

- **Otomatik toplama:** iPhone SMS'leri ve Gmail arka planda kontrol edilir, spam gelince Mac bildirimi çıkar.
- **Sınıflandırma:** Tek mesaj ya da tek seferde 100 mesaj. Spam olasılığı, güven seviyesi ve kararı en çok etkileyen ifadeler gösterilir.
- **Koleksiyon:** Kontrol edilen mesajlar SQLite'a kaydedilir. Filtrelenebilir, aranabilir, tek tıkla etiketlenebilir. “Emin değilim” listesi modelin en kararsız kaldığı mesajları öne alır. CSV ile toplu yüklenip indirilebilir. Telefonuna gelen bir spam'i elle de ekleyebilirsin.
- **Yeniden eğitim:** Temel veri seti ile kullanıcı etiketleri birleştirilip model arka planda yeniden eğitilir. API'yi yeniden başlatmaya gerek kalmadan yeni model devreye girer.
- **Spam türü ve link uyarıları:** Bahis, sahte kargo, banka gibi türler kurallarla belirlenir. Kısaltılmış ve markaya benzetilmiş adresler işaretlenir; hiçbir linke bağlanılmaz.
- **Model geçmişi:** Son 10 model saklanır, tek tıkla geri dönülür. Yeni model belirgin biçimde kötüyse kendiliğinden devreye girmez.
- **İstatistik:** Haftalık spam sayısı ve düzeltme oranı.
- **Telegram botu:** Şüpheli mesajı bota iletip yanıt alırsın (isteğe bağlı).
- **Model karşılaştırma:** Dört model aynı özelliklerle eğitilir, en iyisi otomatik seçilir. Metrikler ve karışıklık matrisi arayüzde görünür.

| Koleksiyon | İstatistik | Model |
|---|---|---|
| ![Koleksiyon ekranı](docs/collection.png) | ![İstatistik ekranı](docs/trends.png) | ![Model ekranı](docs/model.png) |

Görüntülerdeki mesajlar ve gönderenler örnektir.

## Nasıl çalışıyor?

![Sistem akışı](docs/architecture.svg)

**Ön işleme.** Spam mesajlarda link, telefon numarası ve para tutarı her seferinde değişir ama bunların mesajda bulunması başlı başına bir ipucudur. Bu yüzden hepsi `urltoken`, `phonetoken`, `moneytoken` gibi sabit kelimelere çevrilir. Türkçe karakterler de eşitlenir, çünkü SMS'lerin bir kısmı “Bugune ozel” gibi yazılır. Stop-word temizleme ya da kök bulma gibi dile bağlı adımlar yok, bu sayede aynı kod Türkçe mesajlarda da çalışır.

**Özellikler.** Kelime TF-IDF (1-2 gram) ile karakter TF-IDF (3-5 gram) birlikte kullanılır. Karakter n-gram'ları, kelimenin yazımı biraz değiştirildiğinde de benzerliği yakalayabilir.

**Model seçimi.** MultinomialNB, ComplementNB, LogisticRegression ve LinearSVC aynı test setinde karşılaştırılır. Test mesajları metinlerine göre seçildiği için her eğitimde aynı kalır; modeller birbiriyle ve geçmiştekilerle karşılaştırılabilir. Spam F1 skoru en yüksek olan seçilir, eşitlikte precision'a bakılır. Test mesajları son modele de verilmez. Kazanan model tek bir `sklearn.Pipeline` olarak kaydedilir. Ön işleme de pipeline'ın içinde olduğu için eğitimde ve API'de birebir aynı adımlar uygulanır.

**Olasılıklar.** LinearSVC'nin kendi olasılık çıktısı yok. `CalibratedClassifierCV` ile kalibre edildiği için arayüzdeki yüzdeler gerçek olasılıklara karşılık geliyor.

**Açıklama.** Doğrusal modelin kelime ağırlıkları mesajdaki TF-IDF değerleriyle çarpılır; karara en çok katkı veren ifadeler buradan çıkar.

## Sonuçlar

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (İngilizce), [TurkishSMSCollection](https://github.com/onrkrsy/TurkishSMS-Collection) (Türkçe) ve elle yazılmış 122 örnekle eğitildi. Test için ayrılan 1.950 mesajda:

| Model | Doğruluk | Precision | Recall | F1 |
|---|---|---|---|---|
| **LinearSVC (kalibre)** | **99.5%** | **99.8%** | **98.5%** | **99.2%** |
| LogisticRegression | 99.4% | 99.7% | 98.3% | 99.0% |
| MultinomialNB | 97.3% | 96.4% | 94.6% | 95.5% |
| ComplementNB | 96.8% | 95.1% | 94.4% | 94.8% |

Kazanan model, test setine göre:

| Test seti | Mesaj | Precision | Recall | F1 |
|---|---|---|---|---|
| Türkçe SMS | 908 | 99.8% | 100.0% | 99.9% |
| İngilizce SMS | 1.042 | 100.0% | 92.4% | 96.1% |
| **Türkçe günlük** | **40** | **72.7%** | **80.0%** | **76.2%** |

Gerçek kullanıma en yakın satır sonuncusu. Türkçe veri setindeki normal mesajların hepsi kişisel sohbet; banka, kargo ve randevu SMS'i yok. Bu yüzden `data/seed/` altına elle yazılmış örnekler eklendi: `turkish_train.csv` eğitimde, `turkish_eval.csv` yalnızca testte kullanılıyor. Liste küçük olduğu için sonuç yaklaşıktır.

## Kurulum

Python 3.11+ ve Node.js 18+ gerekiyor.

```bash
git clone https://github.com/SwindLer1919/spam-collector.git
cd spam-collector

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m ml.download            # veri setlerini indirir
python -m ml.train               # modeli eğitir (birkaç saniye sürer)

cd frontend && npm install && cd ..
```

> macOS'ta `ml.download` SSL sertifika hatası verirse, Python ile birlikte gelen `Install Certificates.command` dosyasını çalıştır (Uygulamalar → Python 3.x).

## Çalıştırma

İki terminal gerekiyor:

```bash
# API: http://127.0.0.1:8000  (dokümantasyon: /docs)
uvicorn backend.main:app --reload --port 8000

# Arayüz: http://localhost:5173
cd frontend && npm run dev
```

Docker ile tek komut yeterli. İlk açılışta veri seti indirilip model eğitilir:

```bash
docker compose up --build        # http://localhost:8080
```

Arayüzü bir kez derlersen (`cd frontend && npm run build`) ikinci terminale gerek kalmaz; uygulama http://localhost:8000 adresinden açılır.

## Otomatik toplama

`.env.example` dosyasını `.env` adıyla kopyala, kullanacağın kaynağı aç ve uygulamayı yeniden başlat. İlk seferde son 7 gün okunur, sonra dakikada bir yeni mesajlara bakılır. Mesajlar yalnızca bilgisayarındaki `data/collector.db` dosyasına, **şifrelenmeden** kaydedilir.

**iPhone SMS** (Mac gerekir, Docker'da çalışmaz)

1. iPhone'da Ayarlar → Mesajlar → SMS Yönlendirme bölümünden Mac'ini aç. SMS'ler Mac'teki Mesajlar uygulamasında görünmeli.
2. `.env` içinde `SPAM_IMESSAGE_ENABLED=true` yap.
3. Sistem Ayarları → Gizlilik ve Güvenlik → Tam Disk Erişimi listesinde, uygulamayı başlattığın programa (ör. Terminal) izin ver ve o programı kapatıp aç.

**Gmail**

1. Google hesabında 2 Adımlı Doğrulama açık olmalı.
2. https://myaccount.google.com/apppasswords adresinden bir uygulama şifresi oluştur.
3. `.env` içine `SPAM_GMAIL_USER` ve `SPAM_GMAIL_APP_PASSWORD` yaz.

Gelen kutusu salt okunur açılır, e-postalar okundu olarak işaretlenmez.

**Mac açılınca kendiliğinden başlasın**

```bash
python -m backend.autostart install      # kaldırmak için: uninstall
```

Komut, Tam Disk Erişimi listesine eklenecek Python uygulamasını yazar. Bu izin, aynı Python ile çalışan diğer betikler için de geçerli olur.

## Telegram botu

[@BotFather](https://t.me/BotFather) ile bir bot oluştur, verdiği anahtarı `.env` içinde `SPAM_TELEGRAM_TOKEN` olarak yaz ve uygulamayı başlat. Bota bir mesaj attığında sana sohbet numaranı söyler; onu `SPAM_TELEGRAM_ALLOWED_CHATS=[numara]` olarak ekle. Listede olmayan kişiler botu kullanamaz. Bota ilettiğin mesajlar Telegram sunucularından geçer.

## BERTurk karşılaştırması

```bash
pip install -r requirements-bert.txt     # PyTorch ve transformers, büyük bir indirme
python -m ml.compare_berturk
```

Aynı test setlerinde BERTurk'ü ölçer ve sonuçları yan yana yazar. Uygulamanın kullandığı modeli değiştirmez.

## API

Tüm uç noktalar `http://127.0.0.1:8000/docs` adresinden denenebilir.

| Yöntem | Yol | Açıklama |
|---|---|---|
| `POST` | `/api/v1/classify` | Tek mesaj sınıflandır |
| `POST` | `/api/v1/classify/batch` | En fazla 100 mesaj |
| `GET` | `/api/v1/messages` | Koleksiyon (`label`, `labeled`, `uncertain`, `category`, `q`, `limit`, `offset`) |
| `GET` | `/api/v1/messages/export` | CSV indir |
| `POST` | `/api/v1/messages/import` | CSV yükle |
| `POST` | `/api/v1/messages` | Etiketli mesaj ekle |
| `POST` | `/api/v1/messages/{id}/feedback` | Tahmini ya da spam türünü düzelt |
| `DELETE` | `/api/v1/messages/{id}` | Mesajı sil |
| `GET` | `/api/v1/stats` | Koleksiyon istatistikleri |
| `GET` | `/api/v1/stats/timeline` | Haftalık sayılar |
| `GET` | `/api/v1/sync` | Otomatik toplama durumu |
| `POST` | `/api/v1/sync/run` | Kaynakları hemen kontrol et |
| `GET` | `/api/v1/model` | Model bilgisi ve eğitim durumu |
| `POST` | `/api/v1/model/retrain` | Yeniden eğitimi başlat |
| `GET` | `/api/v1/model/versions` | Model geçmişi |
| `POST` | `/api/v1/model/versions/{sürüm}/activate` | Eski modele dön |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "WINNER!! You have won a £1000 prize. Call 09061701461 now!"}'
```

```json
{
  "id": 1,
  "label": "spam",
  "is_spam": true,
  "spam_probability": 0.9999,
  "confidence_level": "Yüksek",
  "keywords": [
    {"term": "phonetoken", "weight": 0.159},
    {"term": "!", "weight": 0.124},
    {"term": "moneytoken", "weight": 0.1}
  ]
}
```

## Proje yapısı

```
spam-collector/
├── ml/
│   ├── dataset.py        # veri indirme, koleksiyonla birleştirme
│   ├── preprocess.py     # metin normalizasyonu
│   ├── categories.py     # spam türü kuralları
│   ├── links.py          # link analizi
│   ├── registry.py       # model geçmişi
│   ├── compare_berturk.py
│   └── train.py          # model karşılaştırma ve kaydetme
├── backend/
│   ├── main.py           # FastAPI uygulaması
│   ├── classifier.py     # tahmin, açıklama, yeniden eğitim
│   ├── db.py             # SQLite mesaj deposu
│   ├── sources/          # iPhone SMS ve Gmail okuyucuları
│   ├── sync.py           # arka planda otomatik toplama
│   ├── telegram_bot.py
│   ├── autostart.py      # Mac açılışında başlatma
│   ├── csvio.py          # CSV yükleme / indirme
│   ├── schemas.py
│   └── routers/api.py
├── data/seed/            # elle yazılmış Türkçe örnekler
├── frontend/             # React + Vite arayüzü
├── tests/                # pytest
├── docker/               # Dockerfile'lar, nginx
└── .github/workflows/    # CI
```

## Testler

```bash
pytest -q                          # 93 test
ruff check . && ruff format --check .
cd frontend && npm run lint && npm run build
```

Testler küçük bir örnek veri setiyle kendi modellerini eğittiği için veri indirmeye gerek duymaz. GitHub Actions her push'ta bu adımları Python 3.11, 3.12 ve 3.13'te çalıştırır.

## Bilinen sınırlar

- Banka ve kargo bildirimlerinin bir kısmı yanlışlıkla spam sayılır. “Emin değilim” listesinden etiketleyip yeniden eğittikçe azalır.
- Model SMS'lerle eğitildi. E-postalarda, özellikle bültenlerde, başarısı ölçülmedi ve daha düşük olması beklenir.
- Kimlik doğrulama yok. Uygulama tek kullanıcılı, yerel kullanım için tasarlandı ve yalnızca kendi bilgisayarından erişilebilir. İnternete açma: siteye giren herkes mesajlarını okuyabilir.

## Lisans

[MIT](LICENSE). Veri setleri: Almeida, T.A. & Gómez Hidalgo, J.M. (2011), [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), UCI Machine Learning Repository, CC BY 4.0. Karasoy, O. & Ballı, S. (2021), Spam SMS Detection for Turkish Language with Deep Text Analysis and Deep Learning Methods, *Arab J Sci Eng*, [doi:10.1007/s13369-021-06187-1](https://doi.org/10.1007/s13369-021-06187-1). Türkçe veri setinin lisansı belirtilmemiştir; bu repoda yer almaz, kurulumda kaynağından indirilir.
