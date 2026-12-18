# Deney planı 2: akrabalık bilen tokenizer

Yazıldığı an: 17 Aralık 2026 gecesi, bu plandaki hiçbir koşu başlamadan. İlk deneyin (deney_plani.md) B, H, HB sonuçları ve Bilge'nin ilk iki koşusu biliniyor.

## Fikirler
1. **Akrabalık tablosu (F).** Her parçanın yanında EKİN-3'ten gelen özellikler durur: kök, ek dizisi (ünlü uyumu ve sertleşme tek biçime indirilmiş), büyük/küçük yazılış, önündeki boşluk ya da işaret. Eğitimde parçanın gömmesi = kendisi + özelliklerinin toplamı (girişte ve çıkışta aynı). Eğitim bitince toplam bir kez hesaplanır, ortaya sıradan bir gömme tablosu çıkar. Çarpanlı gömme bilinen bir fikirdir (Sennrich ve Haddow 2016); burada yeni olan, tablonun tokenizer ile birlikte gelmesi ve kökün Türkçe çözümleyiciden alınması.
2. **En kısa bölme (D).** Kelime birleşme sırasıyla değil, en az parça çıkaracak biçimde bölünür; eşitlikte kökün bittiği yer kazanır.
3. **İşaretli öbekler (P).** Öbekler noktalama da içerebilir (". Bu", ", ama").

## Kurallar
- Seçim yalnız dev_web.bin üzerinde parça sayısına ve küçük modelde (boy h) tohum 0'ın web puanına göre yapılır. Son aday üç tohumla ve bütün testlerle ölçülür.
- Akrabalık tablosunun denetimi: aynı tablo, satırları karıştırılmış (Fk). F işe yarıyor ama Fk yaramıyorsa kazanç bilgiden gelir.
- Adalet: F, modele eğitim sırasında ek parametre verir. B ve Bilge'ye aynı tablo verilmeden "tokenizer daha iyi" denmez, "tokenizer + tablo" denir.
- "Var" ölçütü ilk plandaki gibi: Welch p < 0,05 ve bütün tohumlarda aynı yön.
- Tutmayan fikirler de yazılır.
- Ürün: 32, 64 ve 128 binlik üç boy.

## Ek (17 Aralık 23.30; N8, N8+F3 ve G+F3'ün birer koşusu görüldükten sonra yazıldı)
- Son aday: N8 + F3. Son sözlükler (`son/`) aynı ayarla kuruldu, tek fark 1980-2035 yıllarının sabit parça olması; deney N8 ile yapıldı.
- Adalet koşusu: Bilge'nin tokenizer'ına aynı tablo (G+F3), üç tohum.
- Denetim: yalnız yazılış, boşluk ve harf üçlüsü (F4). EKİN-3 bilgisinin payı F3 - F4 farkıdır.
- Uzun eğitim (boy k, 2500 adım): N8+F3 ile H ve G, birer tohum.
- Büyük harf işareti (N8b) ayrı deneme; N8'i web puanında geçmezse ürüne girmez.

## Ek 2 (18 Aralık 01.10)
- N8b, N8'i birinci tohumda geçti (web -%0,78; bayt hesabındaki sapma en çok %0,04). Tablo da yazılışı bildiği için üstünlük tabloyla birlikte kaybolabilir: N8b+F3 üç tohumla ölçülecek.
- Karar: N8b+F3, üç tohumun web ortalamasında N8+F3'ü geçer ve üçü de aynı yönde olursa ürün büyük harf işaretli olur, yoksa işaretsiz kalır.
