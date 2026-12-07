# Premier Lig Bahis Modeli

Premier Lig verisiyle çalışan, Python'da yazılmış bir skor ve kazanan tahmin modeli.

## Nasıl çalışır?

- **Veri:** Fantasy Premier League'in resmi API'sinden çekilir (anahtar gerekmez):
  takımlar, oynanmış maç sonuçları ve güncel fikstür.
- **Model:** Poisson gol modeli + Dixon-Coles düzeltmesi.
  - Her takım için **hücum gücü** ve **savunma gücü** ile **ev sahibi avantajı**,
    oynanmış maçlardan maksimum olabilirlik (MLE) ile tahmin edilir.
  - Yakın tarihli maçlar daha ağır basar (üstel zaman ağırlığı, yarı ömür 60 gün) —
    böylece güncel form modele yansır.
  - Düşük skorlar (0-0, 1-0, 0-1, 1-1) Dixon-Coles `rho` düzeltmesiyle ayarlanır;
    klasik Poisson bu skorları sistematik olarak yanlış tahmin eder.
- **Çıktı:** beklenen goller (xG), 1/X/2 olasılıkları, en olası 5 skor,
  KG Var ve 2.5 Üst olasılıkları.

## Kullanım

```bash
pip install -r requirements.txt

python3 model.py                       # etkileşimli: fikstürden maç seç
python3 model.py --all                 # sıradaki haftanın tüm maçları
python3 model.py --match Liverpool Leeds
python3 model.py --backtest            # son 4 haftada geriye dönük test
python3 model.py --refresh             # veriyi API'den yeniden çek
```

Veri ilk çalıştırmada `fpl_data.json` dosyasına kaydedilir; her hafta
`--refresh` ile güncellenir.

## Altare'da çalıştırma

Paket: `pl-model-altare-paketi.zip` (model.py, web.py, requirements.txt,
Dockerfile, docker-compose.yml, README.md).

1. Altare panelinde ikinci app slotunda yeni bir Docker App oluştur.
2. Paketteki dosyaları yükle; compose `build:` desteklenmiyorsa imajı bir
   registry'ye yükleyip compose'daki `image:` satırını kullan.
3. Port 8080; uygulama açılışta FPL verisini çekip modeli eğitir,
   veri 6 saatten eskiyse otomatik yeniler (`/refresh` ile elle de yenilenir).
4. Web sayfası sıradaki haftanın tüm tahminlerini gösterir;
   `/api/predict?home=Arsenal&away=Leeds` JSON tahmin verir.

Kaynak kullanımı küçük: ~512 MB RAM sınırı yeterli, Hermes'in yanına sığar.

## Sınırlar (dürüst not)

- Model yalnızca gol verisine bakar: sakatlık, kadro, hava, motivasyon gibi
  faktörler yok.
- Bahis oranlarıyla karşılaştırma (value analizi) henüz yok; modelin
  olasılıkları, oranların ima ettiği olasılıklarla kıyaslanmadan
  "değerli bahis" demek doğru olmaz.
- Backtest isabeti ne olursa olsun hiçbir model kazancı garanti etmez;
  bu bir olasılık aracıdır, kehanet değil.
