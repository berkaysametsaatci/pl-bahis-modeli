# Bahis Modeli v7.1 (Çok Ligli + Flashscore/Sofascore)

## v7.1 değişiklikleri

- **Hafta etiketi düzeltmesi:** PL dışındaki liglerde fikstür başlığı
  artık gerçek hafta numarasını gösteriyor (önceden hep "1. Hafta").
  Oynanmış tur sayısı, öne çekilen ileri tur maçlarının bozmayacağı
  şekilde takım başına maç sayısının medyanıyla hesaplanır.
- **Fikstür tamamlama:** fixtures.csv bir sonraki tura erken
  yuvarlanırsa bu hafta sonunun turu kaybolmuyor; fikstür her zaman
  Flashscore ve TheSportsDB yaklaşan turlarıyla birleştirilir
  (La Liga 16. hafta bu yüzden canlıda görünmüyordu).
- **v7:** Flashscore backend'den maç istatistikleri (xG, şut, korner,
  kart) çekilir; TFF 1. Lig'de son haftaların maçları xG'li oldu ve
  korner/İY/kart marketleri açıldı. Sofascore sunucudan engelli
  olduğundan, Berkay'ın Chrome'undan toplanan istatistikler
  `POST /api/ingest/sofa/<code>` köprüsüyle (INGEST_TOKEN korumalı)
  siteye gönderilir. Eksik eğitim artık tam durumu ezmez
  (lig salınımı düzeltmesi).

Premier Lig, Süper Lig, TFF 1. Lig, La Liga, Bundesliga, Serie A ve
Ligue 1 verisiyle çalışan, profesyonel bahisçiler için tasarlanmış
tahmin, market öneri ve value analiz sistemi.
Canlı adres: https://pl-bahis-modeli.onrender.com

## Ligler ve veri kaynakları

| Lig | Sonuç + istatistik | Fikstür | Oran |
|---|---|---|---|
| Premier Lig | football-data.co.uk (xG dahil) + FPL API | FPL | fixtures.csv |
| Süper Lig | football-data.co.uk (xG dahil) | fixtures.csv / TheSportsDB | fixtures.csv |
| TFF 1. Lig | TheSportsDB + Flashscore istatistikleri + Sofascore köprüsü (xG) | TheSportsDB / Flashscore | — |
| La Liga / Bundesliga / Serie A / Ligue 1 | football-data.co.uk (xG dahil) | fixtures.csv / TheSportsDB | fixtures.csv |

Backend, tüm kaynakları 6 saatte bir otomatik çeker (veri toplayıcı);
sakatlık düzeltmesi yalnızca Premier Lig'de (FPL oyuncu verisi) vardır.
TFF 1. Lig'de xG/şut/korner verisi Flashscore ve Sofascore
köprüsünden gelir; istatistiği olan maçlarda korner/kart/şut/İY
marketleri açılır, olmayanlarda model gol tabanlı çalışır.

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
5. **Korner / kart / şut modelleri:** Hücum-savunma güçleri + negatif
   binom dağılımıyla alt/üst marketleri; kartlarda hakem faktörü.
6. **Sakatlık düzeltmesi:** FPL oyuncu verisinden (oynama ihtimali,
   xG/xA katkısı) kadro gücü kaybı hesaplanır, beklenen gol düzeltilir.
7. **Value analizi:** Canlı şirket oranlarıyla model olasılığı
   karşılaştırılır; EV ve Kelly kasa önerisi hesaplanır.
8. **Analiz motoru:** Maç detayında her takımın genel son 10 maçı,
   ev sahibinin evdeki / deplasman takımının deplasmandaki son 10
   maçı (tarih, rakip, skor, xG, şut, korner), son 5 özetleri,
   1./2. yarı gol kırılımları ve üst/alt yarı rakiplere karşı
   performans; ev-deplasman karşılaştırma kartı.

Nihai 1/X/2 olasılığı Poisson (%70) ile Elo beklentisinin (%30)
karışımıdır; ağırlık geriye dönük testle seçildi.

## Veri (tamamı ücretsiz)

- football-data.co.uk: sonuçlar, İY skorları, xG, şut, korner, kart,
  hakem, kapanış oranları + fixtures.csv ile güncel oranlar
- Fantasy Premier League API: fikstür, oyuncu sakatlık/haber verisi
- met.no: maç saati hava tahmini
- Geçen sezon CSV'si: ikili karşılaşma geçmişi (H2H)

Veri 6 saatte bir otomatik yenilenir. Puan durumu tablosu sitededir.

## Performans (geriye dönük test)

Son 6 hafta, hafta bazlı ileri test: 1/X/2 isabeti ve log-loss ana
sayfada güncel haliyle gösterilir. Value stratejisi (kapanış oranına
karşı %5 üzeri edge) ayrıca test edilir; küçük örneklem uyarısıyla.

## Kullanım

```bash
pip install -r requirements.txt

python3 model.py                       # etkileşimli: fikstürden maç seç
python3 model.py --all                 # sıradaki haftanın tüm maçları
python3 model.py --elo                 # Elo güç tablosu
python3 model.py --match Liverpool Leeds
python3 model.py --backtest            # model + value stratejisi testi
python3 model.py --refresh
python3 web.py                         # web arayüzü (http://localhost:8080)
```

## Yayın (Render)

Repo: github.com/berkaysametsaatci/pl-bahis-modeli
Render Blueprint (`render.yaml`) ile Docker servisi; her push otomatik
deploy tetikler. Ücretsiz plan boşta uyur, ilk açılış yavaş olabilir.

## Sınırlar (dürüst not)

- Sakatlık düzeltmesi FPL "oynama ihtimali" verisine dayanır; kesin
  kadro bilgisi değildir, etkisi üst sınırlıdır.
- Oranlar football-data fixtures.csv'den gelir; hafta geçişlerinde
  bir süre eski haftayı gösterebilir, site yalnızca eşleşen maçlarda
  value gösterir.
- Value backtest'i küçük örneklemlidir; geçmiş ROI gelecek kazancı
  garanti etmez. Hiçbir model kazancı garanti etmez.
