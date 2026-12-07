# Premier Lig Bahis Modeli v3

Premier Lig verisiyle çalışan, profesyonel bahisçiler için tasarlanmış
tahmin ve market öneri sistemi.
Canlı adres: https://pl-bahis-modeli.onrender.com

## Modelin katmanları

1. **Elo güç puanı (satranç sistemi):** Her takım sezona 1500 Elo ile başlar
   (top 6 dahil, kimseye torpil yok). Güçlü takım zayıfı yenerse az,
   zayıf güçlüyü yenerse çok puan kazanır. Gol farkı çarpanı ve
   +60 ev sahibi avantajı uygulanır (K=25).
2. **Son 10 maç formu:** xG (attığı/yediği), şut, isabetli şut, korner,
   gol ve puan ortalamaları; genel ve ev/deplasman ayrımıyla.
3. **xG Poisson skor modeli:** xG'ye dayalı hücum/savunma güçleriyle
   beklenen gol ve skor olasılıkları (Dixon-Coles düzeltmesi).
4. **İlk yarı modeli:** Takım bazında ilk yarı gol paylarından İY 1/X/2,
   İY 0.5/1.5/2.5 alt-üst ve İY/MS kombineleri.
5. **Korner modeli:** Korner hücum/savunma güçleri + negatif binom
   dağılımıyla 7.5–12.5 korner alt/üst marketleri.

Nihai 1/X/2 olasılığı Poisson (%70) ile Elo beklentisinin (%30)
karışımıdır; ağırlık geriye dönük testle seçildi.

## Market önerileri ve adil oran

Her maç için model; MS, çifte şans, gol alt/üst (0.5–4.5), KG,
takım golleri, İY marketleri, korner, Asya handikapı, İY/MS ve
kombineler (örn. 1 & Üst 2.5) dahil tüm marketlerin olasılığını ve
**adil oranını** (1/olasılık) hesaplar. Eşik üstü seçimler
GÜÇLÜ/ORTA güven etiketiyle önerilir; ana sayfada haftanın en güçlü
8 önerisi listelenir. Şirket oranı adil oranın üzerindeyse model
açısından değer (value) vardır.

## Veri

- football-data.co.uk (E0.csv): sonuçlar, İY skorları, xG, şut, korner, oranlar
- Fantasy Premier League API: güncel fikstür

Veri 6 saatte bir otomatik yenilenir.

## Performans (geriye dönük test, son 6 hafta / 70 maç)

- 1/X/2: isabet %54.3, log-loss 0.987 (rastgele ≈ 1.099)
- İY Üst 0.5: isabet %77.1, log-loss 0.563
- Alt 3.5: isabet %70.0, log-loss 0.596
- Korner Üst 9.5: isabet %55.7 (korner doğası gereği gürültülü)

## Kullanım

```bash
pip install -r requirements.txt

python3 model.py                       # etkileşimli: fikstürden maç seç
python3 model.py --all                 # sıradaki haftanın tüm maçları
python3 model.py --elo                 # Elo güç tablosu
python3 model.py --match Liverpool Leeds
python3 model.py --backtest
python3 model.py --refresh
python3 web.py                         # web arayüzü (http://localhost:8080)
```

## Yayın (Render)

Repo: github.com/berkaysametsaatci/pl-bahis-modeli
Render Blueprint (`render.yaml`) ile Docker servisi; her push otomatik
deploy tetikler. Ücretsiz plan boşta uyur, ilk açılış yavaş olabilir.

## Sınırlar (dürüst not)

- Model gol/xG verisine bakar; sakatlık, kadro, motivasyon yok.
- Öneriler olasılığa dayanır; value ancak şirket oranıyla karşılaştırınca
  ortaya çıkar. Hiçbir model kazancı garanti etmez.
