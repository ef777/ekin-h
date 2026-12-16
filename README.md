# EKİN

Türkçe kelimeleri kök ve eklerine ayıran bir model, ve içinden çıktığı deneysel dil modeli EKİN-H.

```
Bilgisayarım açılmıyor, kitaplarımızı evlerinden getirdiler.
→  Bilgisayar|ım  aç|ıl|m|ıyor  kitap|lar|ımız|ı  ev|ler|i|nden  getir|di|ler
```

Güncel sürüm **EKİN-2**: cümlenin tamamını harf harf okur, çalışırken sözlüğe bakmaz. 16 milyon parametre, 32 MB, CPU'da çalışır.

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

[H-Net](https://arxiv.org/abs/2507.07955) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) · [Muon](https://kellerjordan.github.io/posts/muon/) · [zeyrek](https://github.com/obulat/zeyrek) · [Zemberek](https://github.com/ahmetaa/zemberek-nlp) · [deasciifier](https://github.com/emres/turkish-deasciifier) · [MorphBPE](https://aclanthology.org/2026.findings-acl.2068/) · [Morpheus](https://arxiv.org/abs/2606.18717) · [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) · [Universal Dependencies](https://universaldependencies.org) · [Bilge-9B](https://huggingface.co/BILGEM-AI/Bilge-9B-base)

Bilge'nin tokenizer dosyası ve eğitim metinleri bu depoda yok. TÜBİTAK ile bir bağlantısı yoktur.

## Lisans

Kod ve yayınlanan model dosyaları [MIT](LICENSE) lisanslıdır. Eğitim ve ölçümde kullanılan veri kümeleri kendi lisanslarına tabidir ve bu depoda yer almaz.
