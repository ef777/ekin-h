# EKİN-H

Türkçe metni kök ve eklerine kendi içinde ayıran, sabit sözlüğü olmayan deneysel bir dil modeli ve ondan ayrılmış bağımsız bir bölücü (tokenizer).

```
Evlerimizden çıkıp buluştuk.  →  Evlerimiz|den ‖ çık|ıp ‖ buluş|tu|k ‖ .
Öğretmenlerimizin             →  Öğretmen|ler|imiz|in
Kitapçıdaki kitaplarımızı     →  Kitap|çıda|ki ‖ kitap|larımız|ı
```

`|` ek sınırı, `‖` kelime aşamasının sınırı.

## Amaç

Çoğu dil modeli metni sabit bir sözlükteki parçalara böler. Bu sözlükler sık geçen harf dizilerine göre kurulur, Türkçenin kök ve ek yapısını bilmez. Örneğin Bilge-9B'nin tokenizer'ı `Bilgisayarım` kelimesini `Bilg|isay|arım` diye bölüyor.

TÜBİTAK BİLGEM'in Bilge-9B modelini inceledikten sonra şunu merak ettim: Model baytları doğrudan okusa ve nereden böleceğine kendisi karar verse, kökleri daha iyi korur mu? Bu depo o denemenin kodu, modeli ve ölçümleri.

## Sonuç

Üç Türkçe derlemdeki (UD BOUN, Kenet, IMST) 52.338 kelimede, insan kontrollü köklerle:

| | Bilge-9B | EKİN (ek aşaması) |
|---|---:|---:|
| Kökü parçalanmayan kelime | %83,3 | **%91,6** |
| Ekli kelimede kökü tam yerinden ayırma | %16,1 | **%67,6** |
| Böldüğü kelimelerde kökü kırma (düşük iyi) | %54,7 | **%13,7** |
| Aynı kelimeyi her cümlede aynı bölme | **%99,7** | %95,8 |
| Kelime başına parça (düşük iyi) | **1,41** | 1,92 |
| CPU'da hız | **~2.500 KB/sn** | ~8 KB/sn |

![Kökü parçalanmayan kelimelerin oranı](rapor/kok_korunumu.png)

Kök ve ek ayırmada EKİN, hız ve kararlılıkta Bilge açık farkla önde. **Düzgün bölmenin daha iyi bir dil modeli verdiğini göstermedim.** Kökleri düzeltmek bu modelin tahmin başarısını yaklaşık %6 düşürdü.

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

**Başka modellerde kullanılır mı?** Sıfırdan eğitilecek bir modelin ön bölücüsü olarak veya aramada ve sınıflandırmada kök ve ek ayırmak için evet. Bilge, Qwen, Llama gibi eğitilmiş bir modele doğrudan takılamaz, çünkü onlar kendi sözlüklerindeki parça numaralarıyla eğitildi. EKİN parça numarası değil sınır üretir; klasik bir model için çıkan parçalardan ayrıca sözlük kurmak gerekir.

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

**Bedeli.** Bit/bayt değeri yerel testte 1,124'ten 1,195'e çıktı (düşük iyi).

## Ölçümleri tekrarlamak

```bash
pip install -r requirements.txt
mkdir -p veri/ud      # UD Turkish BOUN, Kenet, IMST dev+test ve English EWT test .conllu dosyaları
# veri/bilge_tokenizer.json: huggingface.co/BILGEM-AI/Bilge-9B-base içindeki tokenizer.json (erişim izni ister)
# veri/bpe32k.json: python bpe_egit.py ile üretilir
python testler/kiyas.py
```

Ölçüm betikleri Intel GPU (`xpu`) için yazıldı; başka cihazda `xpu` geçen yerleri değiştirmek gerekir.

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

- Aynı boyut, veri ve süreyle eğitilmiş sabit sözlüklü bir modelle yarışmadı. Asıl soruyu bu deney cevaplayacak.
- Bölünüş her kelimede ideal değil: `göz|l|ük|çül|er|den`, `yılla|r`, `mendi|lle`.
- Aynı kelime farklı cümlelerde farklı bölünebiliyor.
- CPU'da Bilge'den yaklaşık 300 kat yavaş.

## Kaynaklar

[H-Net](https://arxiv.org/abs/2507.07955) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) · [Muon](https://kellerjordan.github.io/posts/muon/) · [zeyrek](https://github.com/obulat/zeyrek) · [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) · [Universal Dependencies](https://universaldependencies.org) · [Bilge-9B](https://huggingface.co/BILGEM-AI/Bilge-9B-base)

Bilge'nin tokenizer dosyası ve eğitim metinleri bu depoda yok. TÜBİTAK ile bir bağlantısı yoktur.
