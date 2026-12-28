# GuardTruth AI — Sahte Haber Tespiti (FET312)

FET312 Derin Öğrenme dersi final projemiz. Temel sorumuz net: önceden eğitilmiş GloVe (100d) kelime vektörleriyle başlatılan bir Bi-LSTM modeli, sıfırdan eğitilen bir Bi-LSTM modeline göre sahte haber tespitinde daha yüksek doğruluk ve makro F1-skoru elde edebilir mi?

## Ekip

- **Ali Mahdi Salih Alhaji** (`23040301003`, `alimahdisalihalhaji@stu.topkapi.edu.tr`): veri temizleme, ön işleme, temel model, A modeli (sıfırdan LSTM/Bi-LSTM/GRU).
- **Ala Buveıdanı** (`24040301051`, `alabuveidani@stu.topkapi.edu.tr`): B modeli (GloVe ile aktarım öğrenmesi), test ve değerlendirme, rapor, sunum videosu.

## Veri seti ve ağırlıklar

Clément Bisaillon'ın Kaggle'daki Fake and Real News veri setini kullanıyoruz (CC BY-NC-SA 4.0):
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Toplam 44.898 haber kaydı var (21.417 gerçek, 23.481 sahte). Sütunlar: `title`, `text`, `subject`, `date`. Sınıf oranlarını koruyarak %70 eğitim (31.428) / %15 doğrulama (6.735) / %15 test (6.735) şeklinde böldük. Veri sızıntısını önlemek için `"WASHINGTON (Reuters) -"` gibi ajans öneklerini regex ile temizliyor, ardından tekrar eden ve boş satırları siliyoruz.

Aktarım öğrenmesi için Stanford NLP'nin Wikipedia 2014 + Gigaword 5 üzerinde eğitilmiş GloVe 100d (`glove.6B.100d.txt`) vektörlerini kullanıyoruz:
https://nlp.stanford.edu/projects/glove/

Sözlük dışı (OOV) kelimeler ortalama vektörle başlatılıp ince ayara (fine-tuning) alınıyor.

## Modeller ve karşılaştırma

- **Temel model:** TF-IDF + Lojistik Regresyon ve çoğunluk sınıfı (Majority Class) referansı.
- **A modeli (sıfırdan):** 100 boyutlu rastgele embedding, 2 katmanlı Bi-LSTM (64 birim), karşılaştırma için GRU (64 birim), dropout 0.3, sigmoid çıkış.
- **B modeli (GloVe):** GloVe 100d üzerinde Bi-LSTM. İki aşamalı eğitim: önce embedding katmanı donduruluyor, sonra `lr=1e-4` ile ince ayar yapılıyor.

Tüm modeller aynı veri bölünmesi, 256 token sınırı, Adam optimizer, en fazla 20 epoch ve erken durdurma (`patience=3`) ile eğitiliyor. Sonuçları üç farklı tohumla (`42`, `123`, `999`) ortalama ± standart sapma olarak raporluyoruz. Ana metrik makro F1; yanında accuracy, precision, recall ve karışıklık matrisi de yer alıyor.

## Colab'da çalıştırma

Notebook'u Google Colab'da açıp çalışma zamanını **T4 GPU** olarak seçin (`Runtime` -> `Change runtime type`).

Repoyu klonlayıp paketleri kurun:

```bash
!git clone https://github.com/AlaBuveidani/GuardTruth-AI-FET312.git
%cd GuardTruth-AI-FET312
!pip install -r requirements.txt
