# EKİN-H

Türkçe kelimeleri kök ve eklerine ayırmayı öğrenen deneysel bir bölücü ve onun içinden çıktığı dil modeli.

```
Evlerimizden çıkıp buluştuk.  →  Evlerimiz|den ‖ çık|ıp ‖ buluş|tu|k ‖ .
Öğretmenlerimizin             →  Öğretmen|ler|imiz|in
Kitapçıdaki kitaplarımızı     →  Kitap|çıda|ki ‖ kitap|larımız|ı
```

`|` ek sınırı, `‖` kelime aşamasının sınırı.

Çalışırken sözlüğe bakmaz, baytları okuyup sınırları tahmin eder. Sınırların yerini ise eğitimde bir Türkçe çözümleyiciden ([zeyrek](https://github.com/obulat/zeyrek)) çıkarılmış kelime listesinden öğrendi.

## Amaç

TÜBİTAK BİLGEM'in Bilge-9B modelini inceledikten sonra şunu merak ettim: Bir dil modeli sabit sözlük yerine baytları doğrudan okusa ve nereden böleceğine kendisi karar verse, Türkçenin köklerini daha iyi korur mu? Bu depo o denemenin kodu, modeli ve ölçümleri.

## Sonuç

Ekli kelimede kökü bozmadan, tam yerinden ayırma oranı (UD BOUN, Kenet, IMST; 33.914 ekli kelime):

| | EKİN | zeyrek | düzeltici + zeyrek | Bilge-9B |
|---|---:|---:|---:|---:|
| Temiz metin | %67,6 | **%78,9** | – | %16,1 |
| Aksansız yazım (`cok guzel`) | %54,4 | %33,8 | **%78,5** | %24,1 |
| Her kelimede bir harf hatası | %41,6 | %3,5 | **%73,3** | %30,0 |
| Aynı kelimeyi her cümlede aynı bölme | %95,8 | **%100** | – | %99,7 |
| CPU'da hız, KB/sn (yaklaşık) | 8 | 11 | ölçülmedi | **2.500** |

Düzeltici: aksansız metinde [deasciifier](https://github.com/emres/turkish-deasciifier), harf hatalarında Zemberek'in yazım denetleyicisi ([zemberek-python](https://github.com/Loodos/zemberek-python)).

![Ekli kelimede kökü tam yerinden ayırma](rapor/kok_ayirma.png)

- **Klasik araçlar önde.** EKİN bozuk metinde yalnız düzelticisiz zeyrek'i geçiyor. Bu iş için bugün bir araç arıyorsanız düzeltici ve zeyrek kullanın.
- **Bilge'nin tokenizer'ını açık farkla geçiyor, ama o bu iş için yapılmadı.** Amacı metni az parçayla ifade etmek. Buradaki fark kötü olduğunu göstermez.
- **Ezber değil, ama genelleme sınırlı.** Test kelimelerinin %85,5'i eğitim listesindeydi (%69,0). Bilerek saklanan kelimelerde sonuç %65,3, listede hiç olmayanlarda %58,5.
- **Daha iyi bir dil modeli verdiğini göstermedim.** Ön deneme aleyhte, aşağıda.

Yöntem, örnekler ve sınırlar: [rapor (PDF)](rapor/EKIN_Bilge_tokenizer_raporu.pdf)

## Bölücüyü kullanmak

Dil modeli gerekmez. 18 milyon parametre, 73 MB, CPU'da çalışır.

```bash
git clone https://github.com/ef777/ekin-h && cd ekin-h
pip install torch numpy safetensors
curl -LO https://github.com/ef777/ekin-h/releases/download/v0.1/ekin_bolucu.safetensors
python bol.py "Öğretmenlerimizin söylediklerini anlayamadık."
```

```python
from ekin.bolucu import Bolucu
b = Bolucu.yukle("ekin_bolucu.safetensors")      # cihaz="cuda" veya "xpu" verilebilir
b.bol("Bilgisayarım açılmıyor.")                  # kelime gruplarının listesi, her grup ek parçaları
```

**Başka modellerde kullanılır mı?** Sıfırdan eğitilecek bir modelin ön bölücüsü olarak evet. Amaç yalnız kök ve ek ayırmaksa düzeltici ve zeyrek daha iyi sonuç verir. Bilge, Qwen, Llama gibi eğitilmiş bir modele doğrudan takılamaz, çünkü onlar kendi sözlüklerindeki parça numaralarıyla eğitildi. EKİN parça numarası değil sınır üretir; klasik bir model için çıkan parçalardan ayrıca sözlük kurmak gerekir.

## Dil modelini denemek

```bash
curl -LO https://github.com/ef777/ekin-h/releases/download/v0.1/ekin_h_205m.safetensors
python sohbet.py ekin_h_205m.safetensors
```

205 milyon parametreli ham bir model. Sohbet eğitimi almadı, yalnız yazının devamını tahmin eder. Ekleri ve cümle yapısını çoğunlukla doğru kurar, ama konu birkaç cümlede dağılır ve bilgileri uydurur. Önbellek kullanmadığı için yavaş yazar.

## Nasıl yapıldı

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

```bash
pip install -r requirements.txt
mkdir -p veri/ud      # UD Turkish BOUN, Kenet, IMST dev+test ve English EWT test .conllu dosyaları
# veri/bilge_tokenizer.json: huggingface.co/BILGEM-AI/Bilge-9B-base içindeki tokenizer.json (erişim izni ister)
# veri/bpe32k.json: python bpe_egit.py ile üretilir
python testler/kiyas.py --cihaz cuda      # cpu, cuda veya xpu
# yazım düzelticili kıyas: adımlar testler/kiyas_duzeltici.py başında
```

`testler/` içindeki diğer betikler geliştirme sırasında Intel GPU (`xpu`) için yazıldı; başka cihazda `xpu` geçen yerleri değiştirmek gerekir.

## Dosyalar

| | |
|---|---|
| `ekin/model.py`, `ekin/gdn.py` | Dil modeli ve Gated DeltaNet çekirdeği |
| `ekin/bolucu.py`, `bol.py` | Bağımsız bölücü ve komut satırı aracı |
| `sohbet.py` | Dil modeliyle metin üretme |
| `egit.py`, `veri_hazirla.py` | A770'te eğitim ve veri hazırlığı |
| `colab/EKIN_Colab.ipynb` | 205M ilk eğitim (A100, kopunca kaldığı yerden sürer) |
| `colab/EKIN_Colab_KOK.ipynb` | Kök ve ek düzeltme eğitimi |
| `testler/` | Kıyas ve doğrulama |

## Eksikler

- Kök etiketleriyle baştan eğitilmiş bir model, aynı boyut, veri ve süreyle klasik bir modelle yarışmadı.
- Klasik araçlara (düzeltici + zeyrek) karşı gösterilmiş bir üstünlüğü yok.
- Bozuk yazım testleri yapay. Gerçek forum veya mesaj metninde ölçülmedi.
- Sınıra karar verirken sağdaki harfleri görmüyor. Ayrı bir araç için bu zorunlu değil; çift yönlü bir sürüm sıradaki adım.
- Bölünüş her kelimede ideal değil: `göz|l|ük|çül|er|den`, `yılla|r`, `mendi|lle`.
- Aynı kelime farklı cümlelerde farklı bölünebiliyor.
- CPU'da Bilge'den yaklaşık 300 kat yavaş.

## Kaynaklar

[H-Net](https://arxiv.org/abs/2507.07955) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) · [Muon](https://kellerjordan.github.io/posts/muon/) · [zeyrek](https://github.com/obulat/zeyrek) · [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) · [Universal Dependencies](https://universaldependencies.org) · [Bilge-9B](https://huggingface.co/BILGEM-AI/Bilge-9B-base)

Bilge'nin tokenizer dosyası ve eğitim metinleri bu depoda yok. TÜBİTAK ile bir bağlantısı yoktur.

## Lisans

Kod ve yayınlanan model dosyaları [MIT](LICENSE) lisanslıdır. Eğitim ve ölçümde kullanılan veri kümeleri kendi lisanslarına tabidir ve bu depoda yer almaz.
