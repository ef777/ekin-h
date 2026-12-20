# EKİN

Türkçe için açık kaynak dil araçları ve bir dil modeli.

- **EKİN-3a**: düz metni alır; kelimeleri, cümleleri, kökü, ekleri, sözlük hâlini, sözcük türünü, ek etiketlerini ve cümle ögelerini verir, yazımı düzeltir. v0.5'te EKİN-3'ün yerini aldı; model ilk kullanımda kendiliğinden iner.
- **EKİN tokenizer 2**: dil modelleri için 32, 64 ve 128 binlik tokenizer, her boyla bir akrabalık tablosu. Ayrıca **kök modu**: kelimelerin %90,5'ini kökünden böler (Bilge %16,8); arama ve çözümleme için. `pip install "git+https://github.com/ef777/ekin-h#subdirectory=ekintok2"`
- **EKİN-LM 150M**: Türkçe için sıfırdan eğitilmiş, sohbet edebilen 148 milyon parametreli dil modeli.

İlk dil modelimiz EKİN-H (205 milyon parametre) performansı düşük olduğu için depodan kaldırıldı, yerine EKİN-LM geldi. Bütün çalışmanın raporu: [rapor/EKIN_raporu.pdf](rapor/EKIN_raporu.pdf).

```
$ python -m ekin3 "Kitaplarımızı evlerinden getirdiler."
  1 Kitaplarımızı      Kitap|lar|ımız|ı       kitap          NOUN   obj          <- getirdiler
  2 evlerinden         ev|ler|i|nden          ev             NOUN   obl          <- getirdiler
  3 getirdiler         getir|di|ler           getir          VERB   root         <- (kök)
```

## English summary

EKİN is a set of open Turkish language tools, built and trained by one person on a home GPU (Intel Arc A770) and a rented Colab A100.

- **EKİN-3** (25M parameters, optional 110M large head) reads raw text character by character and returns sentences, words, roots, suffixes, lemmas, part-of-speech, morphological features and dependency relations, and fixes spelling. On the UD Turkish test sets (BOUN, Kenet, IMST; official CoNLL-18 scoring from raw text) the large version reaches 73.2 LAS against 72.4 for Stanza with BERT, 69.3 for UDPipe 2 and 67.3 for Stanza. On text without Turkish letters or with a typo in every word, its lead over the best competitor grows to 2.6 and 14.9 points. Sentence splitting is weaker than the competitors. Version 0.5 adds **EKİN-3a**, the same small network retrained on labels from an ensemble of three teachers (BERTurk, ELECTRA, Cosmos BERT large). The gains are small: 70.8 LAS against 70.6, sentence splitting 92.3 against 91.5, 67.0 against 66.4 LAS with a typo in every word. It now downloads itself on first use and has JSON output and a local web interface. A second, faster option, **EKİN-3h** (32M parameters, a narrow character layer followed by wide layers over word chunks), runs about 1.9 times faster on CPU with slightly better parsing (71.2 LAS, sentence splitting 94.0) and slightly worse lemmas on misspelled text.
- **EKİN tokenizer 2** comes in 32k, 64k and 128k sizes. It splits words at the root boundary when it has to split, picks the vocabulary that writes text with the fewest pieces, keeps frequent phrases and years as single pieces, and uses capital-letter markers. It is lossless and 15-20 times faster than the Bilge-9B tokenizer on the same machine. Against Bilge-9B (144k), the 64k size uses 5-11% fewer tokens and the 128k size 13-19% fewer.
- **Kinship table.** Each tokenizer size ships with a table that tells a model, during training only, which pieces share a root, a suffix, a casing or character trigrams. After training it is folded into the ordinary embedding matrix. In a small controlled experiment (10.6M-parameter body, 3 seeds) the 64k tokenizer with its table improved bits-per-byte by 3.5-7.4% over the Bilge tokenizer. Most of that gain comes from the table, which also helps Bilge's own tokenizer, and it shrinks with longer training (4.9% at 2.5x steps). How much survives at real model scale is unknown.
- **Root splitting does not help language models.** Re-splitting tokenizer 2's pieces at the roots found by EKİN-3 puts a boundary at the end of the root in 90.5% of suffixed words (tokenizer 2: 34.4%, Bilge: 16.8%), but the same small language model got 0.4-2.2% worse bits-per-byte. It is released separately as an optional root mode (`KokTokenizer`) for search and analysis, not for training language models. A tokenizer that merges each word into one position (half the positions of Bilge) was also tried; it never matched tokenizer 2 in quality and is not released.
- **EKİN-LM 150M** is a plain Transformer trained from scratch in 4 hours on one A100 (1.94B tokens), then tuned for chat. It writes fluent Turkish but invents facts and fails at arithmetic. On the previous model's validation text it scores 0.963 bits per byte against 1.124 for our earlier 205M model EKİN-H, which it replaces.

Everything is MIT licensed. EKİN-3 was trained partly on UD Turkish-IMST (CC BY-NC-SA); check this before commercial use of EKİN-3 and of the tables derived from its output. Full report (Turkish): [rapor/EKIN_raporu.pdf](rapor/EKIN_raporu.pdf).

## EKİN-3

Cümleyi harf harf okuyan 25 milyon parametreli bir ağ. İsteyen, yanına BERTurk tabanlı **büyük boyu** da ekleyebilir (110 milyon parametre daha).

Aşağıdaki sayılar CoNLL-18 yarışmasının resmî ölçüsüyle, düz metinden başlayarak alındı. Test cümleleri (BOUN, Kenet, IMST) eğitimde ve ayar yaparken kullanılmadı. Her rakip, o derlemin kendi modeliyle çalıştırıldı.

| Temiz metin | EKİN-3a | EKİN-3 (v0.3) | EKİN-3 büyük | UDPipe 2 | Stanza | Stanza, BERT'li |
|---|---:|---:|---:|---:|---:|---:|
| Cümle ögeleri (LAS) | 70,8 | 70,6 | **73,2** | 69,3 | 67,3 | 72,4 |
| Sözlük hâli | 93,4 | **93,5** | 93,4 | 93,4 | 93,1 | 93,3 |
| Sözcük türü | 91,4 | 91,3 | 91,8 | 87,4 | 91,7 | **91,9** |
| Cümle bölme | 92,3 | 91,5 | 91,7 | 94,6 | **95,6** | **95,6** |

| Bozuk yazım, cümle ögeleri (LAS) | EKİN-3a | EKİN-3 (v0.3) | EKİN-3 büyük | UDPipe 2 | Stanza | Stanza, BERT'li |
|---|---:|---:|---:|---:|---:|---:|
| Türkçe harfsiz (`cok guzel`) | 70,6 | 70,4 | **73,0** | 66,3 | 63,3 | 70,4 |
| Her kelimede bir harf hatası | 67,0 | 66,4 | **68,9** | 54,0 | 46,5 | 51,6 |

**EKİN-3h (ikinci seçenek, hızlı).** Farklı bir ağ: harfleri iki dar katmanda okur, sonra kelime öbeği başına bir konumda altı geniş katman çalıştırır (32 milyon parametre, 65 MB). Aynı kurul etiketleriyle sıfırdan eğitildi. CPU'da gerçek metinde EKİN-3a'nın yaklaşık 1,9 katı hızlı (dört çekirdek: 441'e karşı 234 kelime/sn, `--hizli` ile 670'e karşı 350).

| Resmî UD testi | EKİN-3a | EKİN-3h |
|---|---:|---:|
| Cümle ögeleri (LAS), temiz | 70,8 | **71,2** |
| Cümle bölme | 92,3 | **94,0** |
| Türkçe harfsiz, LAS | 70,6 | **71,0** |
| Harf hatalı, LAS | 67,0 | 67,0 |
| Harf hatalı, sözlük hâli | **80,0** | 79,0 |
| Ek bölme, v0.3 ile aynı | **%98,6** | %97,8 |

Ek sınırları (kökten sonraki `ler|imiz|in` bölmeleri) EKİN-3a'dan damıtıldı (`ekin3/ek_damit.py`); bu adımda yalnız o katman eğitildi, öteki sayılar değişmedi. Kullanmak için `--model ekin3h` ya da `Ekin3.yukle("ekin3h")`.

EKİN-3a ile v0.3 aynı ölçüm koşusunda karşılaştırıldı; v0.3'ün sayıları bu yüzden önceki tablodan biraz farklı (cümle bölme 91,7 yerine 91,5). Büyük boy ve rakipler v0.3 ölçümünden; büyük boy EKİN-3a'nın yanında ayrıca ölçülmedi.

- **EKİN-3a, v0.3'ten biraz iyi, çok değil.** Cümle ögelerinde +0,2, cümle bölmede +0,9, harf hatalı metinde +0,6 puan. Sözlük hâlinde ve kök ayırmada aynı yerde.
- **Cümle ögelerinde büyük boy önde.** Stanza'nın BERT'li paketine karşı +0,76 puan (%95 aralık 0,34 ile 1,16). Küçük boy ondan 1,9 puan geride, UDPipe ve normal Stanza'dan önde.
- **Sözlük hâlinde fark yok.** Temiz metinde dört araç da aynı yerde.
- **Cümle bölmede gerideyiz.** Özellikle noktalama kullanılmayan yerlerde cümle sonunu kaçırıyor.
- **Kök ayırmada EKİN-2'den biraz iyi:** testte %92,4 (EKİN-2 %91,5), dış testte %88,3 (EKİN-2 %87,8).
- **Bozuk yazımdaki fark, yazım düzeltmenin içeride olmasından geliyor.** Rakiplere önce ayrı bir yazım düzelticisi uygulanırsa harf hatalı metnin sözlük hâlinde UDPipe 3,2, Stanza 2,8 puan öne geçiyor. Bozuk yazım testleri yapay; EKİN-3 eğitimde aynı tür hataları gördü.
- **Hız (CPU, 6 çekirdek):** saniyede yaklaşık 270 sözcük, `--hizli` ile 390 (v0.3 ölçümü). v0.5'te CPU'da hazır dikkat işlemine geçildi, aynı doğrulukla yaklaşık %15 daha hızlı. Yukarıdaki puanlar normal kipin; hızlı kipin doğruluğu geliştirme metninde aynı çıktı. Stanza 670, BERT'li Stanza 130.
- **Özel adlar deneysel.** Vikipedi cümlelerinde F1 85,8 (WikiANN), ama gündelik metinde yanılıyor; kişiyi yer sanabiliyor.

UDPipe'ın Kenet modeli farklı bir tür etiketi geleneği kullandığı için sözcük türü puanı düşük görünüyor; bu satır onun aleyhine okunmamalı.

**Nasıl eğitildi?** Harf gövdesi EKİN-2'den geldi. Üstüne yedi UD derleminin insan etiketleri ve 500 bin ham cümle eklendi. Ham cümleleri, yalnız UD eğitim cümleleriyle ince ayar yapılmış bir BERTurk ([dbmdz](https://huggingface.co/dbmdz/bert-base-turkish-128k-cased), MIT) etiketledi. Küçük boy çalışırken BERT'e ihtiyaç duymaz, ama doğruluğunun bir kısmını ondan öğrendi.

**EKİN-3a.** Aynı ağ, aynı 500 bin ham cümle; bu kez cümleleri üç öğretmenin olasılıklarının ortalaması etiketledi: BERTurk, [ELECTRA](https://huggingface.co/dbmdz/electra-base-turkish-mc4-cased-discriminator) (MIT) ve [Cosmos BERT large](https://huggingface.co/ytu-ce-cosmos/turkish-large-bert-cased) (MIT). Kurulun geliştirme metnindeki LAS'ı 79,9, BERTurk'ün tek başına 79,1. EKİN-3 bu etiketlerle 8 tur daha eğitildi (`ekin3/kurul.py`, `ekin3/egit.py --sozde_ad`).

### Kullanmak

```bash
git clone https://github.com/ef777/ekin-h && cd ekin-h
pip install torch numpy safetensors
python -m ekin3 "Kitabını evde unutmuş."               # ilk çalışmada ekin3a.safetensors (50 MB) iner
python -m ekin3 --conllu metin.txt > cikti.conllu      # Stanza ve UDPipe ile aynı biçim
python -m ekin3 --duzelt "kitapliktaki kitablari okuyormussun"
python -m ekin3 --json metin.txt > cikti.json          # her kelime için bütün bilgiler
python -m ekin3 --sunucu 8000                          # tarayıcıda http://127.0.0.1:8000, JSON için POST /coz
python -m ekin3 --model ekin3h "..."                   # hızlı seçenek (65 MB)
```

Model `~/.cache/ekin3` klasörüne iner (`EKIN3_ONBELLEK` ile değişir). İnternetsiz kullanım için [sürüm sayfasından](https://github.com/ef777/ekin-h/releases/tag/v0.5) indirip `--model ekin3a.safetensors` verin. Cihaz kendiliğinden seçilir (CUDA, Intel `xpu`, Apple `mps`, yoksa CPU); `--cihaz cpu` ile sabitlenir. Eski EKİN-3 v0.3 sürümünde duruyor.

```python
from ekin3 import Ekin3
e = Ekin3.yukle()                                      # ya da Ekin3.yukle("ekin3a.safetensors")
for cumle in e("Kitabını evde unutmuş.", hizli=True):
    for k in cumle:
        print(k.form, k.parcalar, k.lemma, k.tur, k.etiket, k.bas_no, k.bag)
```

Büyük boy için `ekin3_buyuk.pt`, özel adlar için `ekin3_ozel.pt` [v0.3 sürümünden](https://github.com/ef777/ekin-h/releases/tag/v0.3) aynı klasöre indirilir; ilki `--buyuk` ile açılır ve `pip install tokenizers` ister.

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

### Kökten bölmek dil modelini iyileştirmiyor

Tokenizer 2'nin parçalarını bir de EKİN-3'ün bulduğu kök sınırından böldük. Ekli kelimelerde kökün bittiği yerde sınır olan kelimelerin oranı (UD test, 17.071 ekli kelime):

| | Kök sonunda sınır |
|---|---:|
| Bilge-9B | %16,8 |
| Tokenizer 2 | %34,4 |
| Tokenizer 2 + EKİN-3 kökleri | **%90,5** |

Kök ayrımı Bilge'nin 5 katı. Ama aynı küçük dil modeli (10,6 milyon parametrelik gövde, 1 koşu) bu bölmeyle **daha kötü** oldu: web +%2,2, Vikipedi +%2,1, haber +%1,3, bozuk yazı +%0,4 bit/bayt. EKİN-2 döneminin daha küçük sözlüklü denemesinde doğru kök %0,7 kazandırmıştı; daha iyi bir tokenizer'ın üstüne kök bölmesi eklemek kazandırmıyor. Kök sınırının değeri dil modelinde değil, çözümlemede, aramada ve sözlük işlerinde. Bu yüzden tokenizer 2 olduğu gibi duruyor; kökten bölen sürüm ayrı bir seçenek olarak yayında: **kök modu** (`from ekintok import KokTokenizer`, [ekintok2/README.md](ekintok2/README.md#kök-modu)). Tokenizer 2'ye göre %8-27 daha çok parça kullanır.

Her kelimeyi tek konuma toplayan, Bilge'ye göre konum sayısını yarıya indiren bir tokenizer (tokenizer 3) de denendi. Altı farklı ayarda ve iki model boyunda tokenizer 2'nin %0,5-3,7 gerisinde kaldı; yayınlanmadı, başka bir yapıyla denenecek.

## EKİN-LM 150M

Türkçe için sıfırdan eğitilmiş, 148 milyon parametreli dil modeli. Soru sorulabilir, sohbet edilebilir. İlk dil modelimiz EKİN-H'nin yerini aldı.

| Aynı doğrulama metni (2 MB, eğitimden ayrı tutuldu) | Parametre | Eğitim | Bit/bayt (düşük iyi) |
|---|---:|---:|---:|
| **EKİN-LM 150M** | 148M | A100'de 4 saat | **0,963** |
| EKİN-H (kaldırıldı) | 205M | A100'de 8 + 2 saat | 1,124 |

Daha az parametreyle ve daha kısa eğitimle %14 daha iyi. Kıyas tam eşit değil: EKİN-H baytları okuyordu, EKİN-LM tokenizer kullanıyor; ölçü ikisinde de bayt başına bit.

Tokenizer deneyindeki test metinlerinde (eğitimden çıkarıldı): web 0,892, Vikipedi 0,962, haber ve edebiyat 1,226, bozuk yazı 1,683 bit/bayt. Doğru ve yanlış yazılmış cümle çiftlerinde doğruyu seçme %99,9, ek sırası çiftlerinde %99,98.

**Nasıl eğitildi.** Düz bir Transformer: 14 katman, genişlik 768, 12 dikkat başı, 1024 parçalık bağlam; RMSNorm, RoPE, QK-norm, SwiGLU, giriş ve çıkış gömmesi ortak; Muon ve AdamW. Tokenizer, EKİN tokenizer'ın ilk sürümü (64 bin); tokenizer 2 bu eğitim başladığında hazır değildi. Colab'da tek A100'de 4 saat ön eğitim, Türkçe Vikipedi ve FineWeb-2'nin Türkçe bölümünden 1,94 milyar parça. Ardından sohbet eğitimi: [merve/turkish_instructions](https://huggingface.co/datasets/merve/turkish_instructions), [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset)'nın Türkçe bölümü, kendi yazdığımız tanışma ve yazım düzeltme örnekleri. Kod `lm/` klasöründe.

**Nasıl konuşuyor.** Türkçesi akıcı, ekleri ve cümle yapısını doğru kuruyor. Ama küçük bir model: bilgileri uyduruyor, hesap yapamıyor, bazen aynı cümleyi tekrarlamaya başlıyor. Bilgi sorulacak bir asistan değil, deneme ve araştırma modeli. Seçilmemiş örnekler ([lm/ornekler.txt](lm/ornekler.txt)):

> **Sağlıklı beslenmek için üç öneri ver.**
> 1. Sebzeleri ve meyveleri bol miktarda tüketmeye çalışın. 2. Şekerli ve yağlı yiyeceklerden kaçının. 3. Yeterince uyuyun.
>
> **Türkiye'nin başkenti neresidir?**
> Ankara, Türkiye'nin başkenti ve en kalabalık şehri olan Ankara aynı zamanda Türkiye'nin en kalabalık şehirlerinden biridir. (...)
>
> **İstanbul'un fethi hangi yıl oldu?**
> İstanbul'un fethi, 1453'te başladı. İstanbul'un fethinin birinci yılı olan 1457'de II. Mehmed komutasındaki Osmanlı ordusu tarafından fethedildi. (...)
>
> **5 ile 7'nin toplamı kaçtır?**
> 5 ile 7'nin toplamı 6'dır.

```bash
pip install torch numpy "git+https://github.com/ef777/ekin-h#subdirectory=ekintok2"
curl -LO https://github.com/ef777/ekin-h/releases/download/v0.4/ekin_lm_150m_sohbet.pt
curl -LO https://github.com/ef777/ekin-h/releases/download/v0.3/ekin_tok_64k.ekt
cd lm && python konus.py ../ekin_lm_150m_sohbet.pt ../ekin_tok_64k.ekt
```

Sohbet eğitimi almamış ham model: `ekin_lm_150m.pt`. Model önceki soruları hatırlamaz; CPU'da da çalışır.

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

## EKİN-H

İlk sürümdeki bayt okuyan dil modeli EKİN-H (205M) ve onun soldan sağa okuyan bölücüsü, performansı düşük olduğu için depodan kaldırıldı. Yerine [EKİN-LM 150M](#ekin-lm-150m) geldi. Eski dosyalar v0.1 sürümünde ve git geçmişinde duruyor.

## Ölçümleri tekrarlamak

EKİN-2 betikleri `ekin2/` içinde ve o klasörden çalıştırılır. Intel GPU (`xpu`) için yazıldılar; başka cihazda `xpu` geçen yerleri değiştirmek gerekir. Gerekenler: `veri/ud/egitim/` altında Türkçe UD derlemleri, `veri/egitim.bin` (`veri_hazirla.py` üretir), zeyrek ve [zemberek-python](https://github.com/Loodos/zemberek-python).

| Adım | Betik |
|---|---|
| Derlemler, kök sınırı, eğitim/test ayrımı | `veri.py` |
| Rakipler | `stanza_olc.py`, `udpipe_olc.py`, `ud_kiyas.py`, `tt_olc.py`, `zemberek_olc.py`, `rakip.py`, `rakip2.py`, `rakip_bozuk.py`, `zem_bozuk.py`, `eski_olc.py`, `ilk_olc.py` |
| Eğitim | `on_egit.py` → `ince.py` → `etiketle.py` → `ince.py` |
| Test | `son_olc.py`, `tek_bozuk.py`, `analiz.py`, `uzlasi.py`, `tavan.py` |
| Dil modeli yarışı | `lm_hazirla.py say` → `bolucu_kelime.py` → `lm_hazirla.py kur` → `lm_egit.py` → `lm_analiz.py` |

EKİN-LM: `lm/veri.py` → `lm/egit.py` → `lm/iyilestir.py`, ölçüm `lm/olc.py`. Tokenizer 2 deneyi: `tok/kos.py`, `tok/kiyas.py`, plan `tok/deney_plani2.md`.

## Dosyalar

| | |
|---|---|
| `ekin3/` | EKİN-3: Python arayüzü, komut satırı, web arayüzü (`sunucu.py`), ağ, eğitim (`egit.py`, `ogretmen.py`, `kurul.py`), rakipler (`rakip.py`), son sınav (`son_olc.py`, EKİN-3a için `son_olc2.py`) |
| `v3/` | EKİN-3'ün ön aşaması: ham cümlelerin ilk etiketlenmesi, kelime düzeyinde ölçüler |
| `tok/` | Tokenizer: Rust kodu, Python ve Hugging Face arayüzü, dil modeli deneyi |
| `rapor/ekin3.json`, `rapor/ekin3a.json`, `rapor/ekin3h.json` | EKİN-3, EKİN-3a ve EKİN-3h son sınavlarının bütün sayıları |
| `ekin2/bolucu.py`, `ekin2/model.py` | EKİN-2 bölücüsü: Python arayüzü, komut satırı, ağ |
| `ekin2/` içindeki diğerleri | EKİN-2 eğitimi ve bütün karşılaştırmalar |
| `ekintok2/` | Tokenizer 2 paketi: Python, Hugging Face arayüzü, akrabalık tablosu |
| `lm/` | EKİN-LM 150M: ağ, veri hazırlığı, eğitim, sohbet eğitimi, ölçüm, sohbet |
| `veri_hazirla.py` | EKİN-2 deneylerinin eğitim metni |
| `rapor/` | Raporlar ve bütün sayılar |

## Eksikler

- Hatayı klasik araçlara göre üçte bire indirmeyi hedefledim, olmadı. Bu ancak Bilge'ye karşı tuttu.
- Yalnız kökün bittiği yer insan etiketiyle ölçüldü. Eklerin kendi aralarındaki sınırları Zemberek'ten öğrendi, doğruluğu ayrıca ölçülmedi. `anla|yama|dı|k` gibi eksik bölmeler var.
- Bozuk yazım testleri yapay. Gerçek forum veya mesaj metninde ölçülmedi.
- CPU'da saniyede yaklaşık 5 KB işler; klasik bir tokenizer'dan yüzlerce kat yavaş.
- Dil modeli deneyi küçük: 16,8M parametre, yaklaşık 250 MB metin.

## Kaynaklar

[Muon](https://kellerjordan.github.io/posts/muon/) · [Stanza](https://stanfordnlp.github.io/stanza/) · [UDPipe 2](https://ufal.mff.cuni.cz/udpipe/2) · [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-128k-cased) · [WikiANN](https://huggingface.co/datasets/unimelb-nlp/wikiann) · [zeyrek](https://github.com/obulat/zeyrek) · [Zemberek](https://github.com/ahmetaa/zemberek-nlp) · [deasciifier](https://github.com/emres/turkish-deasciifier) · [MorphBPE](https://aclanthology.org/2026.findings-acl.2068/) · [Morpheus](https://arxiv.org/abs/2606.18717) · [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) · [Universal Dependencies](https://universaldependencies.org) · [Bilge-9B](https://huggingface.co/BILGEM-AI/Bilge-9B-base) · [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset) · [merve/turkish_instructions](https://huggingface.co/datasets/merve/turkish_instructions) · [fastText alt kelime](https://arxiv.org/abs/1607.04606) · [Sennrich ve Haddow 2016](https://aclanthology.org/W16-2209/)

Bilge'nin tokenizer dosyası ve eğitim metinleri bu depoda yok. TÜBİTAK ile bir bağlantısı yoktur.

## Lisans

Kod ve yayınlanan model dosyaları [MIT](LICENSE) lisanslıdır. Eğitim ve ölçümde kullanılan veri kümeleri kendi lisanslarına tabidir ve bu depoda yer almaz.

**Ticari kullanım için dikkat:** EKİN-3'ün eğitiminde kullanılan UD Turkish-IMST derlemi CC BY-NC-SA lisanslıdır (öteki UD derlemleri CC BY-SA 4.0). EKİN-3 modelleri ve onların çıktısından kurulan kök ve akrabalık tabloları için ticari kullanımdan önce bu durumu kendiniz değerlendirin. Yazım düzeltmede kullanılan BERTurk MIT lisanslıdır.
