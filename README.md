# Premier Lig Bahis Modeli v2

Premier Lig verisiyle çalışan skor ve kazanan tahmin modeli.
Canlı adres: https://pl-bahis-modeli.onrender.com

## Modelin üç katmanı

1. **Elo güç puanı (satranç sistemi):** Her takım sezona 1500 Elo ile başlar
   (top 6 dahil, kimseye torpil yok). Güçlü takım zayıfı yenerse az,
   zayıf güçlüyü yenerse çok puan kazanır. Gol farkı çarpanı ve
   +60 ev sahibi avantajı uygulanır (K=25).
2. **Son 10 maç formu:** xG (attığı/yediği), şut, isabetli şut, korner,
   gol ve puan ortalamaları; genel ve ev/deplasman ayrımıyla.
3. **xG Poisson skor modeli:** xG'ye dayalı hücum/savunma güçleriyle
   beklenen gol ve skor olasılıkları (Dixon-Coles düzeltmesi).

Nihai 1/X/2 olasılığı Poisson (%70) ile Elo beklentisinin (%30)
karışımıdır; ağırlık geriye dönük testle seçildi.

## Veri

- football-data.co.uk (E0.csv): sonuçlar, xG, şut, korner, oranlar
- Fantasy Premier League API: güncel fikstür

Veri 6 saatte bir otomatik yenilenir.

## Performans (geriye dönük test)

Son 6 hafta (70 maç), hafta bazlı ileri test:
1/X/2 isabeti %54.3, log-loss 0.987 (rastgele ≈ 1.099, v1 modeli 1.024).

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
- Oran karşılaştırması (value) henüz yok.
- Hiçbir model kazancı garanti etmez; bu bir olasılık aracıdır.
