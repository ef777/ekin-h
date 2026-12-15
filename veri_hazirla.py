"""Veri hazırlığı: Türkçe Vikipedi + FineWeb-2 tur_Latn içinden forum sayfaları -> ham UTF-8 bayt dosyaları.

Çıktı (veri/):
  wiki.txt, forum.txt      : belge başına bir kayıt, belgeler \x00 ile ayrılır
  egitim.bin / dogrulama.bin: karışık, uint8 bayt akışı (\x00 = belge ayırıcı)

Kullanım:
  python veri_hazirla.py yokla           # bir FineWeb-2 dosyasında alan adı dağılımını göster
  python veri_hazirla.py wiki
  python veri_hazirla.py forum --dosya 2 --hedef_mb 600
  python veri_hazirla.py birlestir
"""
import os, re, sys, argparse, random, collections, unicodedata
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

KOK = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(KOK, "veri")
os.makedirs(VERI, exist_ok=True)

FW_REPO = "datasets/HuggingFaceFW/fineweb-2/data/tur_Latn/train"

# Forum / soru-cevap / sözlük tarzı Türkçe siteler (url düzeyinde). Kullanıcı adları metinde geçebilir;
# FineWeb-2 zaten PII (e-posta/IP) maskeliyor.
FORUM_RE = re.compile(
    r"(forum|sosyal|technopat\.net|donanimhaber\.com|r10\.net|kadinlarkulubu|"
    r"msxlabs\.org|forumdas|uzmantv|ezberim|"
    r"eksisozluk|uludagsozluk|incisozluk|itusozluk|shiftdelete\.net/forum|"
    r"/konu/|/threads?/|/topic/|showthread|viewtopic|/soru/|/sorular/|"
    r"mynet\.com/forum|frmtr|tahribat|kizlarsoruyor|onedio\.com/haber/.*yorum)",
    re.I,
)


def temizle(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\x00", " ")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def yokla(n_dosya=0, n_rg=20):
    fs = HfFileSystem()
    yol = f"{FW_REPO}/000_{n_dosya:05d}.parquet"
    with fs.open(yol, "rb", block_size=1 << 20) as f:
        pf = pq.ParquetFile(f)
        print("satir grubu:", pf.num_row_groups, "satir:", pf.metadata.num_rows)
        print("sutunlar:", pf.schema_arrow.names)
        sayac, forum, top = collections.Counter(), 0, 0
        for i in range(min(n_rg, pf.num_row_groups)):
            urls = pf.read_row_group(i, columns=["url"]).column("url").to_pylist()
            for u in urls:
                d = re.sub(r"^https?://(www\.)?", "", u).split("/")[0]
                sayac[d] += 1
                if FORUM_RE.search(u):
                    forum += 1
            top += len(urls)
        print(f"forum eslesme: {forum}/{top} = {forum/top:.2%}")
        for d, c in sayac.most_common(40):
            print(f"{c:6d} {d}")


def wiki():
    cikti = os.path.join(VERI, "wiki.txt")
    n, b = 0, 0
    with open(cikti, "wb") as out:
        for dosya in ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]:
            p = hf_hub_download("wikimedia/wikipedia", f"20231101.tr/{dosya}", repo_type="dataset")
            tbl = pq.read_table(p, columns=["title", "text"])
            for baslik, metin in zip(tbl.column("title").to_pylist(), tbl.column("text").to_pylist()):
                metin = temizle(metin)
                if len(metin) < 200:
                    continue
                kayit = (baslik + "\n\n" + metin).encode("utf-8") + b"\x00"
                out.write(kayit)
                n += 1; b += len(kayit)
    print(f"wiki: {n} makale, {b/1e6:.1f} MB")


def forum(n_dosya: int, hedef_mb: int, bas: int = 0, ekle: bool = False):
    fs = HfFileSystem()
    cikti = os.path.join(VERI, "forum.txt")
    toplam, n = 0, 0
    gorulen = set()
    with open(cikti, "ab" if ekle else "wb") as out:
        for k in range(bas, bas + n_dosya):
            yol = f"{FW_REPO}/000_{k:05d}.parquet"
            with fs.open(yol, "rb", block_size=2 << 20) as f:
                pf = pq.ParquetFile(f)
                for i in range(pf.num_row_groups):
                    urls = pf.read_row_group(i, columns=["url"]).column("url").to_pylist()
                    sec = [j for j, u in enumerate(urls) if FORUM_RE.search(u)]
                    if not sec:
                        continue
                    metinler = pf.read_row_group(i, columns=["text"]).column("text").to_pylist()
                    for j in sec:
                        t = temizle(metinler[j])
                        h = hash(t[:500])
                        if len(t) < 300 or h in gorulen:
                            continue
                        gorulen.add(h)
                        kayit = t.encode("utf-8") + b"\x00"
                        out.write(kayit); toplam += len(kayit); n += 1
                    if i % 10 == 0:
                        print(f"dosya {k} rg {i}/{pf.num_row_groups}: {n} belge, {toplam/1e6:.1f} MB", flush=True)
                    if toplam >= hedef_mb * 1e6:
                        print(f"hedefe ulasildi: {n} belge, {toplam/1e6:.1f} MB"); return
    print(f"forum: {n} belge, {toplam/1e6:.1f} MB")


def birlestir(dogrulama_mb=4.0, tohum=0):
    belgeler = []
    for ad in ["wiki.txt", "forum.txt"]:
        p = os.path.join(VERI, ad)
        if not os.path.exists(p):
            continue
        veri = open(p, "rb").read()
        parca = [d for d in veri.split(b"\x00") if d]
        print(ad, len(parca), "belge", f"{len(veri)/1e6:.1f} MB")
        belgeler += parca
    random.Random(tohum).shuffle(belgeler)
    dog, eg, boy = [], [], 0
    for d in belgeler:
        if boy < dogrulama_mb * 1e6:
            dog.append(d); boy += len(d) + 1
        else:
            eg.append(d)
    with open(os.path.join(VERI, "dogrulama.bin"), "wb") as f:
        f.write(b"\x00".join(dog) + b"\x00")
    with open(os.path.join(VERI, "egitim.bin"), "wb") as f:
        f.write(b"\x00".join(eg) + b"\x00")
    print(f"egitim {sum(map(len,eg))/1e6:.1f} MB, dogrulama {sum(map(len,dog))/1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("is_", choices=["yokla", "wiki", "forum", "birlestir"])
    ap.add_argument("--dosya", type=int, default=1)
    ap.add_argument("--bas", type=int, default=0)
    ap.add_argument("--hedef_mb", type=int, default=600)
    ap.add_argument("--ekle", action="store_true")
    a = ap.parse_args()
    if a.is_ == "yokla":
        yokla(a.bas)
    elif a.is_ == "wiki":
        wiki()
    elif a.is_ == "forum":
        forum(a.dosya, a.hedef_mb, a.bas, a.ekle)
    else:
        birlestir()
