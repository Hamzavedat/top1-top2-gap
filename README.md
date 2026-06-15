# LLM Davranış Dinamikleri ve Anlambilim Projesi

Bu proje, bir Büyük Dil Modeli'nin (LLM) ardışık sorgulamalarda verdiği cevaplar arasındaki güven, tereddüt ve token (boşluk) farklılıklarını (logprobs, gap) analiz ederek modelin içgörü dinamiklerini tahmin etmeyi amaçlar.

Özellikle modelin ilk cevabının doğru olup olmadığını, ilerleyen aşamalarda nasıl bir geçiş yaşayacağını ve cevabını değiştirip değiştirmeyeceğini (Change) kestiren makine öğrenmesi modelleri oluşturulmuştur.

## Proje Yapısı

- **`data_preparation.py`**: Ham Google Colab verisini (`gsm8k_RECOVERY_DATA.csv`) analiz için indirir (veya mevcut dosyayı okur), logprobs (olabilirlik) verilerindeki devasa boyutları sadece `"t"` ve `"gap"` bilgilerine indirgeyip (minify) küçültür. Ardından modellerin dengeli eğitilebilmesi için üç farklı (Binary, Multiclass, Change) dengeli (balanced) CSV dosyası (`data/` klasörüne) üretir.
- **`feature_extraction.py`**: Üretilen dengeli (balanced) veri setlerindeki token dizilerini analiz eder. Modeller için `jump_count`, `burst_segments`, `mean_gap` gibi istatistiksel, geçiş (burst) tabanlı ve uç/son (tail) odaklı özellikler çıkarır.
- **`train_binary.py`**: Çıkarılan özellikleri kullanarak, modelin verdiği "İlk Cevabın Doğru veya Yanlış (0/1)" olup olmadığını tahmin eden bir XGBoost modeli eğitir.
- **`train_multiclass.py`**: Modelin sorgulama sürecinde hangi davranış paternine (örn: `correct_correct`, `wrong_correct`, `wrong_wrong_changed` vb.) girdiğini tahmin eden XGBoost modelini eğitir.
- **`train_change.py`**: Sonraki sorgulamalarda modelin "Cevabını Değiştirip (1) Değiştirmeyeceğini (0)" tahmin eder.
- **`run_all.py`**: Özellik çıkarımını ve üç model eğitimini tek tuşla, sırasıyla çalıştıran ana betiktir.
- **`gsm8k_colab_recovery.ipynb`**: Ham veri setinin (GSM8K) model logprobs ve response verileri ile oluşturulması ve toplanmasını içeren Google Colab dosyasıdır. (Modelleme kısmı lokalde gerçekleştirilir.)
- **`results/`**: Modellerin kargaşa matrisi (Confusion Matrix), PCA ve dinamik (Boxplot/Countplot) özellik dağılım grafiklerinin kaydedildiği klasördür.

## Kurulum ve Kullanım

### Gereksinimler

Sisteme gerekli kütüphaneleri kurmak için:

```bash
pip install -r requirements.txt
```

### 1. Veri Kümesini Hazırlama

İlk olarak dengeli veri setlerini ve ham veriyi boyut açısından en verimli hale getirmek için:

```bash
python data_preparation.py
```
> Bu adım otomatik olarak (eğer yoksa) veriyi Google Drive'dan indirecek ve `data/` klasörüne `balanced_*.csv` dosyalarını çıkaracaktır.

### 2. Modelleri Eğitme

Özellik çıkarımı ve model eğitimlerini başlatmak için:

```bash
python run_all.py
```

Eğitim bittikten sonra sonuç metrikleri konsola basılacak ve grafik çıktıları `results/` klasörüne kaydedilecektir.

## Görselleştirmeler (Grafikler)

- **Confusion Matrix**: Modellerin sınıfları (hedef etiketleri) ne kadar doğru tahmin ettiğini gösterir.
- **Feature Importance**: Tahminde en fazla ağırlığa sahip olan özellikleri listeler.
- **PCA 2D Projection**: Modellerin sınırlarını 2 boyutlu uzayda inceler.