# 🤖 GoBestModel — Itinerary Reranking Servisi

> 🇬🇧 For English: [README.md](README.md)

GoBestModel, seyahat rotalarını (itinerary) yalnızca fiyata göre değil, kullanıcının onlarla ne kadar ilgileneceği tahminine göre **yeniden sıralayan** (rerank) bir makine öğrenmesi mikroservisidir. FastAPI ile yazıldı ve bir LightGBM modelini [GoBest](https://github.com/sahinokdem/GoBestBackend) backend'ine sunar.

> Kısaca: backend aday rotaları üretir; bu servis onları skorlayıp en uygun seçenekleri öne çıkaracak şekilde yeniden sıralar.

---

## 🚀 Neden Bu Proje?

Bir seyahat araması aynı rota için çok sayıda rota döndürebilir. Sadece en düşük fiyata göre sıralamak, kullanıcının gerçekte önemsediği dengeleri (süre, aktarma sayısı, şirket, ulaşım türü) göz ardı eder. GoBestModel bu tercihleri etkileşim verisinden öğrenir ve sonuçları buna göre yeniden sıralar.

**Ayrı bir mikroservis** olarak çalışır; böylece .NET backend ML bağımlılıklarından uzak kalır: backend bir rota listesi gönderir, servis sıralanmış listeyi döndürür.

---

## 🧠 Nasıl Çalışır? (Kullanıcı Gözünden)

Backend bir arama için olası seferleri topladığında bu servis:

1. Her rotanın özelliklerine bakar (fiyat, süre, aktarma, şirket, güzergah)
2. Eğitilmiş bir model ile her birine bir **relevance skoru** verir
3. En yüksekten en düşüğe sıralar
4. Sıralanmış listeyi döndürür (istenirse sadece ilk *k* tanesini)

**Sonuç:** kullanıcı en ucuz değil, seçme olasılığı en yüksek seferleri en üstte görür.

---

## 🏗️ Çalışma Akışı

```
[GoBest Backend]
      │  POST /rerank  (rota listesi)
      ▼
[GoBestModel — FastAPI]
      │  1. Her rotayı özelliklere indir (flatten)
      │  2. LightGBM ile skorla (predict_proba)
      │  3. Skora göre sırala, top_k al
      ▼
   sıralı liste  ──►  backend'e geri döner
```

- **API:** FastAPI
- **Model:** LightGBM classifier (One-Hot Encoding'li scikit-learn `Pipeline`)
- **Serving:** model başlangıçta `joblib` ile bir kez yüklenir
- **Dil:** Python

---

## 🧩 Modelin Kullandığı Özellikler

Her rota tek bir özellik satırına indirilir:

**Kategorik (one-hot encoded):**
`origin_city`, `dest_city`, `origin_station`, `dest_station`, `company_name`, `company_mode`

**Sayısal:**
`total_price`, `total_duration_min`, `total_legs`

**Türetilmiş:**
`price_per_min` = `total_price / (1 + total_duration_min)` — bir yolculuğun *süresine göre* pahalı olup olmadığını yakalayan bir fiyat/zaman sinyali.

Model, pozitif bir etkileşim (örn. tıklama) olasılığını tahmin eder ve bu olasılık sıralama skoru olarak kullanılır.

---

## 🗂️ Eğitim Verisi

Model, `csvWriter.py` tarafından üretilen bir **sentetik veri seti** (10k eğitim / 2k test) üzerinde eğitilir. Bu set; Avrupa ve Türkiye şehirleri, şirketler ve istasyonlar arasındaki rotaları simüle eder. Etiketler (`clicked`, `booked`) basit kurallarla (örn. daha ucuz ve daha kısa yolculukların tıklanma/booking olasılığı daha yüksek) ve veriyi gereğinden kolay ayrılabilir yapmamak için eklenen rastgele gürültüyle üretilir.

> Bu, sıralama pipeline'ını uçtan uca geliştirip doğrulamak için bir prototip veri setidir; ileride backend'den gelen gerçek etkileşim loglarıyla değiştirilebilir.

---

## ⚙️ Eğitim ve Değerlendirme

**Eğitim** (`train_binary.py`):

```bash
python train_binary.py --train_csv rerank_train.csv --test_csv rerank_test.csv --label clicked
```

- Bir `ColumnTransformer` (kategorikler için OHE, sayısallar için passthrough) + `LGBMClassifier` pipeline'ı kurar
- Test setinde **ROC-AUC** ve **PR-AUC** raporlar
- Modeli `models/rerank_<label>_lgbm_ohe.pkl` olarak kaydeder
- `--label` `clicked` veya `booked` olabilir

**Sıralama kalitesini ölç** (`evaluate_ndcg.py`):

```bash
python evaluate_ndcg.py --test_csv rerank_test.csv --model_path models/rerank_clicked_lgbm_ohe.pkl --label clicked
```

- `(origin_city, dest_city)` bazında gruplanmış **NDCG@10** hesaplar — yani her rota *içinde* sıralama kalitesi, ki rerank için asıl önemli olan budur.

---

## 🔌 API

### `GET /health`
Modelin yüklü olup olmadığını ve aktif model yolunu döner.

### `POST /rerank`
Bir rota listesi alır ve sıralanmış olarak döner.

**Query parametreleri:** `top_k` (opsiyonel, sadece ilk *k*), `label` (opsiyonel).

**İstek gövdesi:** JSON rota dizisi (bkz. `sample_itins.json`):

```json
[
  {
    "itineraryId": 7757,
    "totalLegs": 1,
    "totalDuration": "04:00:00",
    "legs": [
      {
        "companyName": "FlixBus",
        "companyMode": "Bus",
        "originCity": "Munich",
        "destCity": "Ankara",
        "seatTypeName": "Economy",
        "price": 100.78
      }
    ]
  }
]
```

**Yanıt:**

```json
{
  "ranked": [
    { "itineraryId": 7757, "score": 0.83, "rank": 1 }
  ],
  "count": 1
}
```

---

## 🛠️ Lokal Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (opsiyonel) sentetik veri setini yeniden üret
python csvWriter.py

# bir model eğit
python train_binary.py --label clicked

# servisi çalıştır
uvicorn app:app --reload
```

Model yolu `MODEL_PATH` ortam değişkeniyle değiştirilebilir (varsayılan: `models/rerank_clicked_lgbm_ohe.pkl`).

---

## 📁 Kod Yapısı

```
app.py             – FastAPI servisi: /health, /rerank, özellik çıkarımı, skorlama
train_binary.py    – eğitim pipeline'ı (OHE + LightGBM), model + metadata kaydeder
evaluate_ndcg.py   – rota bazında gruplanmış NDCG@10 değerlendirmesi
csvWriter.py       – sentetik veri seti üreteci
sample_itins.json  – örnek istek gövdesi
models/            – kaydedilmiş model dosyaları
```
