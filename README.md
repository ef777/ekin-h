# EKİN

Türkçe için açık kaynak dil araçları. Üç parçası var:

- **EKİN-3**: düz metni alır; kelimeleri, cümleleri, kökü, ekleri, sözlük hâlini, sözcük türünü, ek etiketlerini ve cümle ögelerini verir, yazımı düzeltir.
- **EKİN tokenizer 2**: dil modelleri için 32, 64 ve 128 binlik tokenizer, her boyla bir akrabalık tablosu. `pip install "git+https://github.com/ef777/ekin-h#subdirectory=ekintok2"`
- **EKİN-H**: ilk deneysel dil modeli.

```
$ python -m ekin3 "Kitaplarımızı evlerinden getirdiler."
  1 Kitaplarımızı      Kitap|lar|ımız|ı       kitap          NOUN   obj          <- getirdiler
  2 evlerinden         ev|ler|i|nden          ev             NOUN   obl          <- getirdiler
  3 getirdiler         getir|di|ler           getir          VERB   root         <- (kök)
```

## EKİN-3

Cümleyi harf harf okuyan 25 milyon parametreli bir ağ. İsteyen, yanına BERTurk tabanlı **büyük boyu** da ekleyebilir (110 milyon parametre daha).

Aşağıdaki sayılar CoNLL-18 yarışmasının resmî ölçüsüyle, düz metinden başlayarak alındı. Test cümleleri (BOUN, Kenet, IMST) eğitimde ve ayar yaparken kullanılmadı. Her rakip, o derlemin kendi modeliyle çalıştırıldı.

| Temiz metin | EKİN-3 | EKİN-3 büyük | UDPipe 2 | Stanza | Stanza, BERT'li |
|---|---:|---:|---:|---:|---:|
| Cümle ögeleri (LAS) | 70,5 | **73,2** | 69,3 | 67,3 | 72,4 |
| Sözlük hâli | **93,4** | **93,4** | **93,4** | 93,1 | 93,3 |
| Sözcük türü | 91,3 | 91,8 | 87,4 | 91,7 | **91,9** |
| Cümle bölme | 91,7 | 91,7 | 94,6 | **95,6** | **95,6** |

| Bozuk yazım, cümle ögeleri (LAS) | EKİN-3 | EKİN-3 büyük | UDPipe 2 | Stanza | Stanza, BERT'li |
|---|---:|---:|---:|---:|---:|
| Türkçe harfsiz (`cok guzel`) | 70,4 | **73,0** | 66,3 | 63,3 | 70,4 |
| Her kelimede bir harf hatası | 66,4 | **68,9** | 54,0 | 46,5 | 51,6 |

- **Cümle ögelerinde büyük boy önde.** Stanza'nın BERT'li paketine karşı +0,76 puan (%95 aralık 0,34 ile 1,16). Küçük boy ondan 1,9 puan geride, UDPipe ve normal Stanza'dan önde.
- **Sözlük hâlinde fark yok.** Temiz metinde dört araç da aynı yerde.
- **Cümle bölmede gerideyiz.** Özellikle noktalama kullanılmayan yerlerde cümle sonunu kaçırıyor.
- **Kök ayırmada EKİN-2'den biraz iyi:** testte %92,4 (EKİN-2 %91,5), dış testte %88,3 (EKİN-2 %87,8).
- **Bozuk yazımdaki fark, yazım düzeltmenin içeride olmasından geliyor.** Rakiplere önce ayrı bir yazım düzelticisi uygulanırsa harf hatalı metnin sözlük hâlinde UDPipe 3,2, Stanza 2,8 puan öne geçiyor. Bozuk yazım testleri yapay; EKİN-3 eğitimde aynı tür hataları gördü.
- **Hız (CPU, 6 çekirdek):** saniyede yaklaşık 270 sözcük, `--hizli` ile 390. Yukarıdaki puanlar normal kipin; hızlı kipin doğruluğu geliştirme metninde aynı çıktı. Stanza 670, BERT'li Stanza 130.
- **Özel adlar deneysel.** Vikipedi cümlelerinde F1 85,8 (WikiANN), ama gündelik metinde yanılıyor; kişiyi yer sanabiliyor.

UDPipe'ın Kenet modeli farklı bir tür etiketi geleneği kullandığı için sözcük türü puanı düşük görünüyor; bu satır onun aleyhine okunmamalı.

**Nasıl eğitildi?** Harf gövdesi EKİN-2'den geldi. Üstüne yedi UD derleminin insan etiketleri ve 500 bin ham cümle eklendi. Ham cümleleri, yalnız UD eğitim cümleleriyle ince ayar yapılmış bir BERTurk ([dbmdz](https://huggingface.co/dbmdz/bert-base-turkish-128k-cased), MIT) etiketledi. Küçük boy çalışırken BERT'e ihtiyaç duymaz, ama doğruluğunun bir kısmını ondan öğrendi.

### Kullanmak

```bash
git clone https://github.com/ef777/ekin-h && cd ekin-h
pip install torch numpy safetensors
curl -LO https://github.com/ef777/ekin-h/releases/download/v0.3/ekin3.safetensors
python -m ekin3 "Kitabını evde unutmuş."
python -m ekin3 --conllu metin.txt > cikti.conllu      # Stanza ve UDPipe ile aynı biçim
python -m ekin3 --duzelt "kitapliktaki kitablari okuyormussun"
```

```python
from ekin3 import Ekin3
e = Ekin3.yukle("ekin3.safetensors")
for cumle in e("Kitabını evde unutmuş.", hizli=True):
    for k in cumle:
        print(k.form, k.parcalar, k.lemma, k.tur, k.etiket, k.bas_no, k.bag)
```

Büyük boy için `ekin3_buyuk.pt`, özel adlar için `ekin3_ozel.pt` aynı klasöre indirilir; ilki `--buyuk` ile açılır ve `pip install tokenizers` ister.

## EKİN tokenizer 2

Ayrıntısı ve kullanımı: [ekintok2/README.md](ekintok2/README.md). Kısaca, Bilge-9B'nin tokenizer'ına göre:

| | Web | Vikipedi | Haber ve edebiyat | Bozuk yazı |
|---|---:|---:|---:|---:|
| Parça sayısı, 64 bin | −%7,6 | −%10,8 | −%7,7 | −%5,0 |
| Parça sayısı, 128 bin | −%16,6 | −%19,2 | −%16,3 | −%13,3 |
| Küçük dil modeli, 64 bin + akrabalık tablosu (bit/bayt, 3 koşu) | −%6,9 | −%6,0 | −%3,5 | −%7,4 |
| Aynı, Bilge'ye de aynı tablo takılınca | −%1,4 | −%1,0 | −%0,8 | −%2,4 |
| Aynı, 2,5 kat uzun eğitim (1 koşu) | −%4,9 | −%4,2 | −%2,5 | −%6,1 |

Dil modelindeki kazancın çoğu akrabalık tablosundan geliyor ve eğitim uzadıkça küçülüyor. Tablo her tokenizer'a takılabilir. Deney planı koşulardan önce yazıldı: [tok/deney_plani2.md](tok/deney_plani2.md).

## EKİN tokenizer (ilk sürüm)

Dil modeli eğitenler için. Sık kelimeler ve sık kelime öbekleri tek parça olur; bölünmesi gereken kelime önce kökünün bittiği yerden bölünür. Kök bilgisi tabloda durduğu için çalışırken model gerekmez.

| | EKİN 64 bin | EKİN 128 bin | Bilge-9B (144 bin) |
|---|---:|---:|---:|
| Web metni, parça sayısı | 1.686.991 | **1.534.652** | 1.738.976 |
| Vikipedi | 745.414 | **682.613** | 778.548 |
| Haber ve edebiyat | 88.103 | **80.887** | 90.079 |
| Bozuk yazım | 2.403.792 | **2.211.602** | 2.431.184 |
| Hız, tek çekirdek | **59 MB/sn** | | 2,5 MB/sn |
| Hız, bütün çekirdekler | **338 MB/sn** | | 15–18 MB/sn |

- **64 binlik sözlük Bilge'nin 144 binliğinden %1 ile %4 az parça kullanıyor**, 128 binlik %9 ile %12 az.
- **Tasarruf kökten değil, kelime ve öbeklerden geliyor.** Aynı tokenizer'ın kök sınırı olmayan hâli web metninde %0,6 daha az parça kullanıyor.
- **Kayıpsız.** Bütün test metni ve 200 bin rastgele dizi bayt bayt aynı geri geldi.
- **Kıyas tam eşit değil.** Bilge'nin sözlüğü kod ve başka dilleri de kapsıyor, EKİN'inki yalnız Türkçe metinle kuruldu.
- **Eğitilmiş bir modele sonradan takılamaz.** Sıfırdan eğitilecek modeller içindir.

### Doğru kök dil modelini iyileştiriyor mu?

**Küçük modelde evet, ama az.** Aynı model (gövdesi 10,6 milyon parametre) aynı sayıda adımla sıfırdan eğitildi, yalnız tokenizer değişti. Her satır üç koşunun ortalaması; ölçü bit/bayt, düşük iyi:

| Tokenizer | Web | Vikipedi | Haber ve edebiyat | Bozuk yazı |
|---|---|---|---|---|
| **EKİN 64 bin** | **1,368** | **1,418** | **1,585** | **2,292** |
| Düz BPE 64 bin | 1,373 | 1,423 | 1,594 | 2,312 |
| EKİN, kök bilgisi çıkarılmış | 1,375 | 1,426 | 1,599 | 2,304 |
| Bilge-9B (144 bin) | 1,387 | 1,439 | 1,599 | 2,352 |

| EKİN'in farkı (eksi iyi) | Web | Vikipedi | Haber ve edebiyat | Bozuk yazı |
|---|---|---|---|---|
| Bilge'ye göre | −%1,4 | −%1,4 | −%0,9 | −%2,6 |
| Köksüz hâline göre | −%0,6 | −%0,6 | −%0,9 | −%0,5 |
| Düz BPE'ye göre | −%0,4* | −%0,3* | −%0,6 | −%0,9 |

\* p > 0,05: yön aynı ama fark kesin değil. Ötekilerde p < 0,05 ve üç koşunun üçü de aynı yönde.

Kazanç kökten geliyor: kök bilgisi çıkarılınca dört testte de kötüleşti. Sık öbekler parça sayısını azaltıyor ama modeli iyileştirmiyor. Bilge ile farkın önemli bir bölümü ise kökten değil, sözlüğün yalnız Türkçeye ayrılmasından; düz BPE de Bilge'yi geçiyor. Bilge'nin tokenizer'ı çok dilli ve çok daha büyük bir model için yapıldı, bu yüzden sonuç büyük modellere genellenemez. [Deney planı](tok/deney_plani.md) koşulardan önce yazıldı; ev bilgisayarında kısaltmak gerekti, rastgele bölen sürüm ve büyük model koşulmadı. Bütün sayılar: [rapor/tokenizer_deneyi.json](rapor/tokenizer_deneyi.json).

Daha küçük sözlüklü (16 bin) önceki denemede doğru kök %0,7 kazandırmıştı, ayrıntısı [aşağıda](#doğru-kök-dil-modeline-yarıyor-mu).

```bash
cd tok/rust && cargo build --release && cd ..        # Windows için hazır ekintok.dll yayın dosyalarında
```

```python
from ekintok import Tokenizer                         # ya da transformers ile: from hf import EkinTokenizer
t = Tokenizer("ekin_tok_64k.ekt")
t.parcala("Öğretmenlerimizin söylediklerini anlayamadık.")
```

# EKİN-2 ve öncesi

Buradan sonrası önceki sürümleri anlatır; sayılar o günkü testlerin sayılarıdır. EKİN-2 yalnız kök ve ek ayırır, 16 milyon parametredir ve hâlâ kullanılabilir.

## Amaç

TÜBİTAK BİLGEM'in Bilge-9B modelini inceledikten sonra şunu merak ettim: Türkçenin köklerini bozmayan bir bölücü eğitilebilir mi, ve bu bir dil modeline gerçekten yarar mı? Bu depo o denemenin kodu, modelleri ve ölçümleri.

## Sonuç

Ekli kelimede kökü tam yerinden ayırma oranı. Doğru cevaplar insan etiketi, cümleler eğitimde görülmedi:

| | EKİN-2 | Zemberek (cümle) | Güçlendirilmiş zeyrek | Bilge-9B |
|---|---:|---:|---:|---:|
| Test: BOUN, Kenet, IMST (17.070 kelime) | **%91,5** | %91,0 | %89,9 | %15,5 |
| Dış test: PUD, GB (13.154 kelime) | **%87,8** | %85,6 | %85,8 | %12,1 |
| Aksansız yazım (`cok guzel`) | **%91,1** | %90,1 | %89,4 | – |
| Her kelimede bir harf hatası | **%86,5** | %82,8 | %82,2 | – |

Güçlendirilmiş zeyrek: hangi çözümü seçeceğini EKİN-2 ile aynı insan etiketlerinden öğrenen [zeyrek](https://github.com/obulat/zeyrek). Bozuk yazımda iki klasik araca da önce yazım düzeltici uygulandı, EKİN-2'ye uygulanmadı.

![Ekli kelimede kökü tam yerinden ayırma](rapor/ekin2_kok.png)

- **Klasik araçları geçti, ama temiz metinde fark küçük.** Zemberek'e karşı +0,5 puan (%95 aralık 0,05 ile 0,96). Dış testte +2,1, harf hatalarında +3,7 puan.
- **Kalan hatalar iki yerde toplanıyor.** Derlemlerin kökünde hemfikir olduğu kelimelerde doğruluk %98,5. Hataların %39'u derlemlerin çeliştiği (`içinde`, `önemli`), %38'i eğitimde hiç geçmemiş kelimelerde. Çelişkili olanlarda Zemberek daha iyi.
- **Bilge'nin tokenizer'ı bu iş için yapılmadı.** Amacı metni az parçayla ifade etmek. Buradaki fark kötü olduğunu göstermez.

### Stanza ve UDPipe

İkisi de UD derlemleriyle eğitilmiş sinir ağı. Kök sonu, verdikleri lemmadan aynı kuralla çıkarıldı; her araçta üç modelden (BOUN, IMST, Kenet) testte en iyisi yazıldı.

| Test (17.070 kelime) | EKİN-2 | UDPipe 2 | Stanza |
|---|---:|---:|---:|
| Temiz | %91,5 | %91,4 | %88,9 |
| Aksansız | **%91,1** | %81,0 | %80,4 |
| Aksansız, rakibe düzeltici | %91,1 | %91,1 | %88,8 |
| Harf hatası | **%86,5** | %66,6 | %61,0 |
| Harf hatası, rakibe düzeltici | **%86,5** | %85,6 | %83,4 |

- **UDPipe ile temiz metinde fark yok.** Her cümlede o derlemin kendi modeli seçilirse UDPipe önde (%91,9).
- **Düzeltici olmadan ikisi de bozuk yazıda çok düşüyor.** EKİN-2 eğitimde aynı tür yapay hataları gördü, onlar görmedi.
- **Eğitim verisi eşit değil.** EKİN-2 yedi derlemle, onların her modeli tek derlemle eğitildi. Öte yandan lemma bulmak, yalnız kök sonunu bulmaktan daha zor bir iş.
- Betikler: `stanza_olc.py`, `udpipe_olc.py`, `ud_kiyas.py`.

### Doğru kök dil modeline yarıyor mu?

Evet, ama az. Üç tokenizer, aynı 16,8M parametreli Transformer, aynı hesap, üçer tohum:

| | Bit/bayt (düşük iyi) |
|---|---:|
| Kökün bittiği yeri aşmayan BPE | **1,241** ± 0,003 |
| Düz BPE | 1,250 ± 0,001 |
| Aynı kelimelerde rastgele bir yeri aşmayan BPE | 1,343 ± 0,002 |

Doğru kök %0,7 kazandırdı, rastgele sınır %7,5 kaybettirdi. Kazanç sık geçen kelimelerden geldi; hiç görülmemiş kelimelerde kök sınırı %1,2 zarar verdi. Aynı metin %7,7 daha fazla parça ediyor. Büyük modelde ne olacağını bilmiyoruz.

Yöntem, sınırlar ve bütün sayılar: [EKİN-2 raporu (PDF)](rapor/EKIN2_raporu.pdf) · [ekin2.json](rapor/ekin2.json)

## Bölücüyü kullanmak

```bash
git clone https://github.com/ef777/ekin-h && cd ekin-h
pip install torch numpy safetensors
curl -LO https://github.com/ef777/ekin-h/releases/download/v0.2/ekin2_bolucu.safetensors
python ekin2/bolucu.py "Öğretmenlerimizin söylediklerini anlayamadık."
```

```python
from ekin2.bolucu import Bolucu2
b = Bolucu2.yukle("ekin2_bolucu.safetensors")      # cihaz="cuda" veya "xpu" verilebilir
b.bol("Kitaplarımızı okudular.")                    # [('Kitap', ['lar', 'ımız', 'ı']), ('oku', ['du', 'lar'])]
b.sinirlar("Kitaplarımızı okudular.")               # metindeki konumlar: [(0, 13, 5, [8, 12]), ...]
```

**Başka modellerde kullanılır mı?** Sıfırdan eğitilecek bir modelin ön bölücüsü olarak evet; nasıl yapıldığı `ekin2/lm_hazirla.py` içinde. Bilge, Qwen, Llama gibi eğitilmiş bir modele sonradan takılamaz, çünkü onlar kendi sözlüklerindeki parça numaralarıyla eğitildi.

**Nasıl eğitildi?** Tamamı evdeki Intel Arc A770'te, bir gecede: 75 dakika bozulmuş harfleri geri bulma, makinenin etiketlediği 500 bin cümle, sonra yedi Türkçe derlemden 57.780 cümlenin insan etiketleri.

## EKİN-H: ilk sürüm ve dil modeli

Buradan sonrası ilk denemeyi anlatır. O modelin bölücüsü soldan sağa okuyordu ve klasik araçların gerisinde kalmıştı (o günkü ölçüyle temiz metinde %67,6, zeyrek %78,9; EKİN-2'nin testinde ve ölçüsünde %67,9). Ayrıntısı [ilk raporda](rapor/EKIN_Bilge_tokenizer_raporu.pdf). Eski bölücü `bol.py` ve v0.1 dosyalarıyla hâlâ çalışır.

### Dil modelini denemek

```bash
curl -LO https://github.com/ef777/ekin-h/releases/download/v0.1/ekin_h_205m.safetensors
python sohbet.py ekin_h_205m.safetensors
```

205 milyon parametreli ham bir model. Sohbet eğitimi almadı, yalnız yazının devamını tahmin eder. Ekleri ve cümle yapısını çoğunlukla doğru kurar, ama konu birkaç cümlede dağılır ve bilgileri uydurur. Önbellek kullanmadığı için yavaş yazar.

### Nasıl yapıldı

**Mimari.** Model UTF-8 baytlarını okur. H-Net'teki gibi iki aşamada böler: baytlardan eklere, eklerden kelime boyundaki gruplara. Ana ağ bu gruplar üzerinde çalışır, sonra çıktı tekrar baytlara açılır. Ana ağda her üç Gated DeltaNet katmanını bir kapılı attention katmanı izler; aralarında çok akışlı artık bağlantılar (mHC) var. Eğitimde Muon ve AdamW kullanıldı. Harflerin ortasından (`ç`, `ş`, `ğ` iki bayttır) bölmek yasak.

**Eğitim.** Türkçe Vikipedi ve FineWeb-2'nin Türkçe bölümü. İlk denemeler Intel Arc A770'te, 205M model Colab'da A100'de 8 + 2 saat eğitildi ve toplamda yaklaşık 3,7 GB metin gördü. Bu, aynı boydaki iyi modellerin gördüğünün çok küçük bir kısmı.

**İlk deneme tutmadı.** 8 saat serbest öğrenen model kökleri rastgele bölmeden bile kötü koruyordu. Örneklere göz atınca ekleri buluyor gibi görünüyordu, ölçünce öyle olmadığı çıktı. Sınır sayısını ayarlayan kayıp, sınırların *nereye* düşeceğini belirlemiyor.

**Düzeltme.** Türkçe çözümleyici zeyrek ile 188 bin kelimelik bir kök ve ek sözlüğü çıkardım ve iki saat boyunca modele doğru sınırları gösteren ek bir kayıp ekledim. Kelimelerin %5'ini bilerek dışarıda bıraktım; model onların ek sınırlarını da 0,90 F1 ile buluyor. Yani ekleri kendi kendine keşfetmedi, öğretildi, ama öğrendiğini görmediği kelimelere taşıyor.

**Bedeli.** Bit/bayt değeri (BPB, düşük iyi) yerel testte 1,124'ten 1,195'e çıktı, %6,3 kötüleşti. Aynı 2 saati serbest eğitimle geçiren bir model eğitmediğim için gerçek bedeli bilmiyorum.

**Klasik modelle ön deneme.** Intel Arc A770'te, aynı test metninde:

| | Parametre | Süre | Görülen metin | BPB |
|---|---:|---:|---:|---:|
| Klasik Transformer, BPE 32K | 44M | 60 dk | 261 MB | **1,389** |
| EKİN, kök etiketi yok | 55M | 60 dk | ~60 MB | 1,747 |
| EKİN, kök etiketi yok | 55M | 240 dk | ~245 MB | 1,504 |

Klasik model önde. Kıyas tam eşit değil: klasik modelin öğrenme hızı sonunda sıfıra indirilmişti, EKİN'inki indirilmemişti. 205M modelin 1,124'ü çok daha fazla hesapla elde edildi, bu tabloyla kıyaslanamaz.

## Ölçümleri tekrarlamak

EKİN-2 betikleri `ekin2/` içinde ve o klasörden çalıştırılır. Intel GPU (`xpu`) için yazıldılar; başka cihazda `xpu` geçen yerleri değiştirmek gerekir. Gerekenler: `veri/ud/egitim/` altında Türkçe UD derlemleri, `veri/egitim.bin` (`veri_hazirla.py` üretir), zeyrek ve [zemberek-python](https://github.com/Loodos/zemberek-python).

| Adım | Betik |
|---|---|
| Derlemler, kök sınırı, eğitim/test ayrımı | `veri.py` |
| Rakipler | `stanza_olc.py`, `udpipe_olc.py`, `ud_kiyas.py`, `tt_olc.py`, `zemberek_olc.py`, `rakip.py`, `rakip2.py`, `rakip_bozuk.py`, `zem_bozuk.py`, `eski_olc.py`, `ilk_olc.py` |
| Eğitim | `on_egit.py` → `ince.py` → `etiketle.py` → `ince.py` |
| Test | `son_olc.py`, `tek_bozuk.py`, `analiz.py`, `uzlasi.py`, `tavan.py` |
| Dil modeli yarışı | `lm_hazirla.py say` → `bolucu_kelime.py` → `lm_hazirla.py kur` → `lm_egit.py` → `lm_analiz.py` |

İlk sürümün ölçümü: `python testler/kiyas.py --cihaz cuda`, adımlar dosyaların başında.

## Dosyalar

| | |
|---|---|
| `ekin3/` | EKİN-3: Python arayüzü, komut satırı, ağ, eğitim (`egit.py`, `ogretmen.py`), rakipler (`rakip.py`), son sınav (`son_olc.py`) |
| `v3/` | EKİN-3'ün ön aşaması: ham cümlelerin ilk etiketlenmesi, kelime düzeyinde ölçüler |
| `tok/` | Tokenizer: Rust kodu, Python ve Hugging Face arayüzü, dil modeli deneyi |
| `rapor/ekin3.json` | EKİN-3 son sınavının bütün sayıları |
| `ekin2/bolucu.py`, `ekin2/model.py` | EKİN-2 bölücüsü: Python arayüzü, komut satırı, ağ |
| `ekin2/` içindeki diğerleri | EKİN-2 eğitimi ve bütün karşılaştırmalar |
| `ekin/`, `bol.py`, `sohbet.py` | EKİN-H dil modeli ve ilk bölücü |
| `egit.py`, `veri_hazirla.py`, `colab/` | EKİN-H eğitimi |
| `testler/`, `rapor/` | İlk sürümün ölçümleri, raporlar |

## Eksikler

- Hatayı klasik araçlara göre üçte bire indirmeyi hedefledim, olmadı. Bu ancak Bilge'ye karşı tuttu.
- Yalnız kökün bittiği yer insan etiketiyle ölçüldü. Eklerin kendi aralarındaki sınırları Zemberek'ten öğrendi, doğruluğu ayrıca ölçülmedi. `anla|yama|dı|k` gibi eksik bölmeler var.
- Bozuk yazım testleri yapay. Gerçek forum veya mesaj metninde ölçülmedi.
- CPU'da saniyede yaklaşık 5 KB işler; klasik bir tokenizer'dan yüzlerce kat yavaş.
- Dil modeli deneyi küçük: 16,8M parametre, yaklaşık 250 MB metin.

## Kaynaklar

[H-Net](https://arxiv.org/abs/2507.07955) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) · [Muon](https://kellerjordan.github.io/posts/muon/) · [Stanza](https://stanfordnlp.github.io/stanza/) · [UDPipe 2](https://ufal.mff.cuni.cz/udpipe/2) · [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-128k-cased) · [WikiANN](https://huggingface.co/datasets/unimelb-nlp/wikiann) · [zeyrek](https://github.com/obulat/zeyrek) · [Zemberek](https://github.com/ahmetaa/zemberek-nlp) · [deasciifier](https://github.com/emres/turkish-deasciifier) · [MorphBPE](https://aclanthology.org/2026.findings-acl.2068/) · [Morpheus](https://arxiv.org/abs/2606.18717) · [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) · [Universal Dependencies](https://universaldependencies.org) · [Bilge-9B](https://huggingface.co/BILGEM-AI/Bilge-9B-base)

Bilge'nin tokenizer dosyası ve eğitim metinleri bu depoda yok. TÜBİTAK ile bir bağlantısı yoktur.

## Lisans

Kod ve yayınlanan model dosyaları [MIT](LICENSE) lisanslıdır. Eğitim ve ölçümde kullanılan veri kümeleri kendi lisanslarına tabidir ve bu depoda yer almaz.

**Ticari kullanım için dikkat:** EKİN-3'ün eğitiminde kullanılan UD Turkish-IMST derlemi CC BY-NC-SA lisanslıdır (öteki UD derlemleri CC BY-SA 4.0). EKİN-3 modelleri ve onların çıktısından kurulan kök ve akrabalık tabloları için ticari kullanımdan önce bu durumu kendiniz değerlendirin. Yazım düzeltmede kullanılan BERTurk MIT lisanslıdır.
