# ekintok 2

Türkçe dil modeli eğitenler için tokenizer. Üç boyu var: 32, 64 ve 128 bin parça. Her boyla birlikte bir **akrabalık tablosu** geliyor; tablo eğitim sırasında modele "kitap", " Kitap" ve " kitaplarımız" parçalarının akraba olduğunu baştan söylüyor.

```bash
pip install "git+https://github.com/ef777/ekin-h#subdirectory=ekintok2"
```

```python
from ekintok import Tokenizer
t = Tokenizer("64k")                      # ilk seferde ~13 MB iner; "32k", "128k" ya da .ekt yolu
ids = t.kodla("Kitaplarımızı 2027'de getirdiler.")
t.coz(ids)                                # aynı metin, bayt bayt
t.parcala("YAPILANLARDAN")                # ['⇪', ' yap', 'ılanlardan']
t.toplu(metinler)                         # bütün çekirdeklerle
```

Hugging Face ile (`pip install "ekintok[hf] @ git+https://github.com/ef777/ekin-h#subdirectory=ekintok2"`):

```python
from ekintok.hf import EkinTokenizer
tok = EkinTokenizer("64k")                # 16 özel parça ve sohbet şablonu hazır
```

Akrabalık tablosu (`torch` gerekir):

```python
from ekintok import dosya
from ekintok.akraba import tak, sok
tak(model, dosya("64k_akraba"))           # eğitimden önce
...                                       # olağan eğitim
sok(model)                                # tablo gömmeye yazılır; model yine sıradan bir modeldir
```

`tak` modelin ilk çıktısını değiştirmez, ek parametreler sıfırdan başlar. `sok` sonrası parametre sayısı, katman adları ve kayıt biçimi `tak` öncesiyle aynıdır; model tablo olmadan çalışır ve paylaşılır. Giriş ve çıkış gömmesi bağlı modellerde bağ korunur.

## Ne yapıyor

- **En az parçaya böler.** Sözlük, metni en az parçayla yazacak biçimde seçildi (önce geniş bir aday listesi, sonra her adayın çıkarılınca ne kadar parça ekleyeceği tam hesaplanarak 9 turda budama). Eşitlikte kökün bittiği yerden böler; kök bilgisi EKİN-3'ün çıkardığı 775 bin kök kaydından gelir.
- **Sık öbekler tek parça.** "olarak da", ". Bu" gibi; 64 binlik sözlükte 8 bin öbek var.
- **Büyük harf işareti.** "YAPILANLAR" ile "yapılanlar" aynı parçaları kullanır, önüne ⇪ gelir; ilk harfi büyük kelimelere ⇧. İşaret yalnız daha az parça çıkarıyorsa kullanılır.
- **1980-2035 arası yıllar tek parça.**
- **Kayıpsız.** Her bayt dizisi geri gelir. Deneme metinleri ve 200 bin rastgele, bozuk ve karışık yazılmış metinde (emoji, başka alfabeler, ters büyük-küçük harf, Türkçe İ/ı) bir tane bile bozulan çıkmadı.

## Sayılar

Bölme, Bilge-9B'nin tokenizer'ına göre (144 bin parça). Aynı test metinlerinde toplam parça sayısı farkı, eksi daha az parça:

| | Web | Vikipedi | Haber ve edebiyat | Bozuk yazı |
|---|---:|---:|---:|---:|
| 32 bin | +%3,1 | −%0,7 | +%2,7 | +%3,9 |
| **64 bin** | **−%7,6** | **−%10,8** | **−%7,7** | **−%5,0** |
| 128 bin | −%16,6 | −%19,2 | −%16,3 | −%13,3 |

32 binlik, sözlüğü Bilge'ninkinin beşte biri olduğu hâlde ona yakın. Kıyas tam eşit değil: Bilge'nin sözlüğü kodu ve başka dilleri de kapsıyor, bu sözlük yalnız Türkçe metinle kuruldu.

Dil modeli: aynı küçük model (gövdesi 10,6 milyon parametre), aynı adım sayısı, yalnız tokenizer değişiyor. Ölçü bit/bayt, düşük iyi. 64 binlik sözlük + akrabalık tablosu, Bilge'nin tokenizer'ına göre:

| | Web | Vikipedi | Haber ve edebiyat | Bozuk yazı |
|---|---:|---:|---:|---:|
| Bilge, tablosuz (3 koşu) | −%6,9 | −%6,0 | −%3,5 | −%7,4 |
| Bilge + aynı tablo (3 koşu) | −%1,4 | −%1,0 | −%0,8 | −%2,4 |
| Bilge, tablosuz, 2,5 kat uzun eğitim (1 koşu) | −%4,9 | −%4,2 | −%2,5 | −%6,1 |

Üç koşulu satırlarda dört testin hepsinde p < 0,005 ve üç koşunun üçü aynı yönde.

Bu tablolardan çıkanlar:

- **Kazancın çoğu akrabalık tablosundan geliyor, bölmeden değil.** Aynı tablo Bilge'nin tokenizer'ına takılınca Bilge de %5,5 iyileşiyor. Tablo her tokenizer için kurulabilir (`tok/akraba.py`).
- **Tablonun içinde de en büyük pay basit harf üçlülerinin.** Yalnız yazılış ve harf üçlüsü bilen tablo web metninde %3,7 kazandırdı, EKİN-3'ün kök ve ek bilgisi üstüne yaklaşık 1 puan ekledi (birer koşu). Harf üçlüsü fikri yeni değil (fastText); kökten gelen özellikle birlikte çarpanlı gömme de bilinen bir yöntem (Sennrich ve Haddow, 2016).
- **Eğitim uzadıkça kazanç küçülüyor.** 2,5 kat uzun eğitimde %6,9 → %4,9. Model akrabalığı zamanla kendisi de öğreniyor. Büyük ve uzun eğitilen modellerde farkın ne kadar kalacağını bu deney söylemiyor; en çok küçük modellere ve az veriye yarar gibi görünüyor.
- **Büyük harf işareti, tablo takılıyken de küçük bir kazanç verdi:** web −%0,6, Vikipedi −%0,3, bozuk yazı −%0,4 (üç koşu); haberde fark yok.
- Dil modeli deneyleri yalnız 64 binlik boyla yapıldı.

Bütün koşular ve deney planı: `tok/deney_plani2.md`, `tok/lm/`.

## Kök modu

Yalnız 64k için, ayrı bir seçenek. Sık kelimeleri, [EKİN-3](../README.md#ekin-3)'ün bulduğu kökün bittiği yerden yeniden böler:

```python
from ekintok import KokTokenizer
t = KokTokenizer()                        # ekin2_64k.ekt + 0,3 MB kök tablosu (ilk seferde iner)
t.parcala("Kitaplarımızı evlerinden getirdiler.")
# ['Kitap', 'larımızı', ' ev', 'lerinden', ' getir', 'diler', '.']      tokenizer 2: ' evlerinden', ' getirdiler'
```

| UD test, 17.071 ekli kelime | Kökün bittiği yerde sınır |
|---|---:|
| Bilge-9B | %16,8 |
| Tokenizer 2 (64k) | %34,4 |
| **Kök modu** | **%90,5** |

- **Dil modeli eğitmek için önerilmez.** Aynı küçük dil modelinde bit/bayt %0,4-2,2 kötüleşti (web, Vikipedi, haber, bozuk yazı). Model kök ile eki zaten kendi ayırıyor; daha çok parça görmek ona bir şey katmıyor.
- **Daha çok parça kullanır:** tokenizer 2'ye göre web metninde %27, Vikipedi'de %23, haberde %25, bozuk yazıda %8 fazla.
- **Ne işe yarar:** kök arama, sözlük, terim çıkarma, kelime sayımı; kökü parçanın kendisinden okumak gereken her iş.
- Kayıpsızdır, sözlük aynıdır (aynı 64 bin kimlik). Tablo en sık 300 bin kelime türünden 35 bininin yeni bölmesini taşır; ötekilere dokunmaz. Model çalıştırmaz, tablodan okur.

## Hız

Aynı makinede, kart boştayken, web metni: tek çekirdekte 16-21 MB/sn, bütün çekirdeklerde 180-250 MB/sn. Bilge'nin tokenizer'ı (Hugging Face `tokenizers`) aynı ölçümde tek çekirdekte 1,2, bütün çekirdeklerde 12,6 MB/sn. Önceki EKİN tokenizer'ı (64 bin) bu sürümden biraz hızlı: 25 ve 300 MB/sn.

## Bilinmesi gerekenler

- **Eğitilmiş bir modele sonradan takılamaz.** Sıfırdan eğitilecek modeller içindir.
- **Parçaları tek tek çözmeyin.** Büyük harf işareti sonraki parçayı etkiler; `coz([256])` boş döner, `coz([parça])` küçük harf verir. Model kelime kelime yazarken metni o ana kadarki bütün parçalardan yeniden çözün (Hugging Face'in `TextStreamer`'ı zaten böyle yapar).
- **Seyrek büyük harfli kelimeler hâlâ parçalanıyor:** "Zürafanın" → Z|ü|raf|a|nın.
- Tablo, EKİN-3'ün çıktısından kuruldu; EKİN-3'ün eğitiminde ticari kullanıma kapalı IMST derlemi de vardı. Aşağıdaki lisans notuna bakın.
- Hazır kitaplık Windows (x86-64) ve Linux (x86-64, glibc 2.34+) için. Başka sistemde `tok/rust` klasöründe `cargo build --release` ve `EKINTOK` ortam değişkeni.

## Lisans

Kod ve dosyalar MIT. EKİN-3, eğitiminde kullanılan UD Turkish-IMST derlemi CC BY-NC-SA lisanslıdır; kök tablosu ve akrabalık tabloları EKİN-3'ün çıktısından kurulduğu için ticari kullanımdan önce bu durumu kendiniz değerlendirin.
