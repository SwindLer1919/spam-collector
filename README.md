# Spam Collector

[![CI](https://github.com/SwindLer1919/spam-collector/actions/workflows/ci.yml/badge.svg)](https://github.com/SwindLer1919/spam-collector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/react-19-61DAFB?logo=react&logoColor=black)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

SMS ve e-posta metinlerini spam ya da normal olarak sınıflandıran bir web uygulaması. Kontrol edilen her mesajı kaydeder, yanlış tahminleri kullanıcının düzeltmesine izin verir ve bu düzeltmelerle modeli yeniden eğitir. Yani zamanla kendi topladığı veriden öğrenir.

![Sınıflandırma ekranı](docs/classify.png)

## Özellikler

- **Sınıflandırma:** Tek mesaj ya da tek seferde 100 mesaj. Spam olasılığı, güven seviyesi ve kararı en çok etkileyen ifadeler gösterilir.
- **Koleksiyon:** Kontrol edilen mesajlar SQLite'a kaydedilir. Filtrelenebilir, aranabilir, tek tıkla etiketlenebilir. Telefonuna gelen bir spam'i elle de ekleyebilirsin.
- **Yeniden eğitim:** Temel veri seti ile kullanıcı etiketleri birleştirilip model arka planda yeniden eğitilir. API'yi yeniden başlatmaya gerek kalmadan yeni model devreye girer.
- **Model karşılaştırma:** Dört model aynı özelliklerle eğitilir, en iyisi otomatik seçilir. Metrikler ve karışıklık matrisi arayüzde görünür.

| Koleksiyon | Model |
|---|---|
| ![Koleksiyon ekranı](docs/collection.png) | ![Model ekranı](docs/model.png) |

## Nasıl çalışıyor?

```mermaid
flowchart LR
    A[Mesaj] --> B[FastAPI]
    B --> C[Model]
    C --> D[Sonuç]
    D -- kullanıcı düzeltmesi --> E[(SQLite)]
    E -- yeniden eğit --> F[ml/train.py]
    G[(UCI veri seti)] --> F
    F --> C
```

**Ön işleme.** Spam mesajlarda link, telefon numarası ve para tutarı her seferinde değişir ama bunların mesajda bulunması başlı başına bir ipucudur. Bu yüzden hepsi `urltoken`, `phonetoken`, `moneytoken` gibi sabit kelimelere çevrilir. Stop-word temizleme ya da kök bulma gibi dile bağlı adımlar yok, bu sayede aynı kod Türkçe mesajlarda da çalışır.

**Özellikler.** Kelime TF-IDF (1-2 gram) ile karakter TF-IDF (3-5 gram) birlikte kullanılır. Karakter n-gram'ları, kelimenin yazımı biraz değiştirildiğinde de benzerliği yakalayabilir.

**Model seçimi.** MultinomialNB, ComplementNB, LogisticRegression ve LinearSVC aynı %20'lik test setinde karşılaştırılır. Spam F1 skoru en yüksek olan seçilir, eşitlikte precision'a bakılır. Kazanan model tüm veriyle yeniden eğitilip tek bir `sklearn.Pipeline` olarak kaydedilir. Ön işleme de pipeline'ın içinde olduğu için eğitimde ve API'de birebir aynı adımlar uygulanır.

**Olasılıklar.** LinearSVC'nin kendi olasılık çıktısı yok. `CalibratedClassifierCV` ile kalibre edildiği için arayüzdeki yüzdeler gerçek olasılıklara karşılık geliyor.

**Açıklama.** Doğrusal modelin kelime ağırlıkları mesajdaki TF-IDF değerleriyle çarpılır; karara en çok katkı veren ifadeler buradan çıkar.

## Sonuçlar

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) üzerinde, yinelenen mesajlar çıkarıldıktan sonra kalan 5.160 mesajla (642 spam):

| Model | Doğruluk | Precision | Recall | F1 |
|---|---|---|---|---|
| **LinearSVC (kalibre)** | **99.0%** | **99.2%** | 93.0% | **96.0%** |
| LogisticRegression | 98.9% | 98.4% | 93.0% | 95.6% |
| MultinomialNB | 98.7% | 96.8% | 93.0% | 94.8% |
| ComplementNB | 98.4% | 93.7% | 93.0% | 93.3% |

Test setindeki 904 normal mesajdan yalnızca 1'i yanlışlıkla spam sayıldı: içinde "$700", "$900" ve "!!!" geçen bir tatil mesajı. 128 spam'den 9'u kaçtı ve bunların hiçbirinde link ya da telefon numarası yoktu; çoğu sıradan bir sohbet mesajına benziyordu.

## Kurulum

Python 3.11+ ve Node.js 18+ gerekiyor.

```bash
git clone https://github.com/SwindLer1919/spam-collector.git
cd spam-collector

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m ml.download            # veri setini indirir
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

## API

Tüm uç noktalar `http://127.0.0.1:8000/docs` adresinden denenebilir.

| Yöntem | Yol | Açıklama |
|---|---|---|
| `POST` | `/api/v1/classify` | Tek mesaj sınıflandır |
| `POST` | `/api/v1/classify/batch` | En fazla 100 mesaj |
| `GET` | `/api/v1/messages` | Koleksiyon (`label`, `labeled`, `q`, `limit`, `offset`) |
| `POST` | `/api/v1/messages` | Etiketli mesaj ekle |
| `POST` | `/api/v1/messages/{id}/feedback` | Tahmini düzelt |
| `DELETE` | `/api/v1/messages/{id}` | Mesajı sil |
| `GET` | `/api/v1/stats` | Koleksiyon istatistikleri |
| `GET` | `/api/v1/model` | Model bilgisi ve eğitim durumu |
| `POST` | `/api/v1/model/retrain` | Yeniden eğitimi başlat |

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
│   └── train.py          # model karşılaştırma ve kaydetme
├── backend/
│   ├── main.py           # FastAPI uygulaması
│   ├── classifier.py     # tahmin, açıklama, yeniden eğitim
│   ├── db.py             # SQLite mesaj deposu
│   ├── schemas.py
│   └── routers/api.py
├── frontend/             # React + Vite arayüzü
├── tests/                # pytest
├── docker/               # Dockerfile'lar, nginx
└── .github/workflows/    # CI
```

## Testler

```bash
pytest -q                          # 36 test
ruff check . && ruff format --check .
cd frontend && npm run lint && npm run build
```

Testler küçük bir örnek veri setiyle kendi modellerini eğittiği için veri indirmeye gerek duymaz. GitHub Actions her push'ta bu adımları Python 3.11, 3.12 ve 3.13'te çalıştırır.

## Bilinen sınırlar

- Temel veri seti İngilizce. Türkçe spam'ler şu an çoğunlukla link, tutar ve telefon gibi dilden bağımsız işaretlerle yakalanıyor. Türkçe mesajları etiketleyip modeli yeniden eğittikçe sonuçlar iyileşir.
- Recall %93 civarında, yani yaklaşık her 14 spam'den biri kaçıyor. Kaçanlar genelde link ya da numara içermeyen, normal bir mesaja benzeyen spam'ler.
- Kimlik doğrulama yok. Uygulama tek kullanıcılı, yerel kullanım için tasarlandı.

## Lisans

[MIT](LICENSE). Veri seti: Almeida, T.A. & Gómez Hidalgo, J.M. (2011), [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), UCI Machine Learning Repository, CC BY 4.0.
