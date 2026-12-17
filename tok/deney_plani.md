# Deney planı: kök hizalı tokenizer

Yazıldığı an: 16 Aralık 2026, hiçbir dil modeli koşusu başlamadan. Sonuçlar gelince bu dosyanın üstü değiştirilmez, altına "sapmalar" bölümü eklenir.

## Soru

Türkçe kelimeyi kökün bittiği yerden bölen bir tokenizer, (a) daha az parça, (b) daha yüksek hız, (c) aynı hesapla daha iyi bir dil modeli verir mi? Bilge-9B'nin tokenizer'ına göre nerede durur?

## Kıyaslananlar

| Kod | Tokenizer | Neden |
|---|---|---|
| B | Düz BPE, bizim metnimizle eğitilmiş | Asıl kontrol |
| E | Kök sınırını hiç aşmayan BPE | Önceki deneyin kazananı |
| H | Kök hizalı: sık kelime ve sık kelime öbeği tek parça olabilir, bölünen kelime önce kökün bittiği yerden bölünür | Asıl aday |
| HR | H ile aynı, ama bölünme yeri rastgele | "Doğru yer" etkisini ölçer |
| HB | H ile aynı (öbekler dahil), ama kelime içi düz BPE | Kazancın kökten mi, öbekten mi geldiğini ayırır |
| G | Bilge-9B tokenizer'ı, olduğu gibi (144 bin) | Gerçek dünya referansı |

B, E, H, HR, HB aynı sözlük boyunda ve aynı metinle kurulur.

## Hipotezler

- H1: H, aynı sözlük boyundaki B'den düşük bit/bayt verir.
- H2: H, aynı metni B'den az parçayla yazar.
- H3: HR, H'den kötüdür (doğru yer önemlidir).
- H4: H'nin B'ye üstünlüğü bozuk yazılmış metinde daha büyüktür.
- H5: H, G'den küçük sözlükle aynı metni daha az parçayla yazar ve aynı hesapla daha düşük bit/bayt verir.

## Koşullar

- Aynı model, aynı parça sayısı, aynı öğrenme hızı programı (sıfıra yakın inen), aynı yığın; yani hesap eşit. Görülen metin miktarı (bayt) ayrıca yazılır.
- Her tokenizer için en az 3 tohum. Yetişirse ikinci bir model boyu.
- Ana ölçü bit/bayt (BPB). Test kümeleri: (1) görülmemiş web metni, (2) Vikipedi, (3) haber ve edebiyat (UD derlemleri), (4) birincinin Türkçe harfsiz ve harf hatalı hâlleri.
- Yardımcı ölçüler: bayt/parça, kodlama hızı (tek çekirdek ve 12 çekirdek), kelime sıklığına göre BPB.
- Her tokenizer'da encode → decode bütün test metninde bayt bayt aynı olmalı; olmayan yarışa girmez.

## Neye başarı denecek

- Bir fark, tohumlar arası Welch testinde p < 0,05 ve bütün tohumlarda aynı yöndeyse "var" sayılır.
- "Bilge'den iyi tokenizer" cümlesi ancak üçü birden tutarsa kurulur: daha az parça, daha hızlı, aynı hesapla daha düşük BPB. Yalnız Türkçe metin ve denenen model boyu için. Bilge'nin sözlüğü kod ve başka dilleri de kapsıyor; bu her yerde belirtilir.
- H, B'yi geçemezse sonuç öyle yazılır.

## Bilinen sınır

Ev kartında (A770) model boyları küçük kalacak. Sonuç milyarlarca parametreli modellere genellenemez.

## Ek (aynı gece, yine hiçbir dil modeli koşusu başlamadan)

Tokenizer'lar kurulduktan sonra kesinleşen ayrıntılar:

- Ortak sözlük boyu 64 bin. Öbek sayısı (8 bin) test metnine bakılmadan, ayrı bir geliştirme metninde parça sayısına göre seçildi. 128 binlik sürüm (24 bin öbek) Bilge'ye sözlük boyu yakın kıyas için eklenir.
- Kök tablosu: eğitim metninde en az 3 kez geçen kelimeler EKİN-3 ile bölünür; cümle içinde görülmüş olanlarda en sık bölünüş alınır. Tabloda olmayan kelime düz BPE'ye kalır.
- TurkishTokenizer yarışa girmez: 2.000 paragraflık denemede encode → decode metni aynen geri vermiyor. Parça sayısı ve hızı yine raporlanır.
- Model boyları: küçük (gövde yaklaşık 10 milyon parametre) bütün tokenizer'larla; daha büyük boy yalnız B, H ve G ile. Büyük boyun amacı farkın boyla kapanıp kapanmadığına bakmak.
- Tohum sayısı: küçük boyda B ve H için 5, ötekiler için 3; büyük boyda en az 2.
- Ek ölçüler: kelime sıklığına göre BPB; ünlü uyumu çiftleri; ek sırası çiftleri (aynı kelimenin iki eki yer değiştirir, model doğru olana daha yüksek olasılık vermeli).
- Belge üzerinde eşlenik yeniden örnekleme ile %95 aralık da verilir.

## Sapmalar ve sonradan kesinleşenler

- 17 Aralık, hiçbir koşu tamamlanmadan: adım sayısı küçük boyda 2.500, büyük boyda 4.000 olarak belirlendi (yığın 40 ve 24 dizi, dizi 384 parça). İlk düşünülen sayılar bunun yaklaşık iki katıydı; ev kartında bir günden uzun sürüyordu.
- 17 Aralık akşamı, iki uzun koşu (B ve H, birer tohum) bittikten sonra: deney kısaltıldı. Ev bilgisayarında bellek yetmediği için uzun sıra yarıda kaldı. Yeni sıra: yalnız B, H, HB ve G; küçük boy, 1.000 adım, üçer tohum. HR, E, 128 binlik sürüm ve büyük boy koşulmadı, yani H3 ve boyla ilgili soru bu deneyde cevapsız. Kısaltma kararı alınırken görülen tek sonuç: H, B'den web metninde %0,6 iyiydi.
