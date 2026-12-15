"""Colab veri hazırlığı — yarıda kalırsa kaldığı KAYNAKTAN devam eder.

Kaynaklar (sırayla): Türkçe Vikipedi (2 parquet) + FineWeb-2 tur_Latn (000_00000, 000_00001, ...)
Çıktı (Drive): <cikti>/parcalar/<kaynak>_<k>.bin  (belgeler \x00 ile ayrılmış ham UTF-8)
               <cikti>/dogrulama.bin               (tutulan belgeler, ~8 MB)
               <cikti>/manifest.json               {"bitti": [kaynaklar], "parcalar": {...}, "toplam_bayt": n}
Bir kaynak tamamen yazılmadan "bitti" listesine girmez; yarım kalan kaynağın parçaları silinip baştan alınır.
"""
import os, sys, json, time, glob, argparse, shutil, unicodedata, re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

FW_REPO = "HuggingFaceFW/fineweb-2"
WIKI = [("wikimedia/wikipedia", "20231101.tr/train-00000-of-00002.parquet"),
        ("wikimedia/wikipedia", "20231101.tr/train-00001-of-00002.parquet")]


def yaz(m):
    print(f"[veri {time.strftime('%H:%M:%S')}] {m}", flush=True)


def temizle(t):
    t = t.replace("\x00", " ")
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


class Manifest:
    def __init__(self, yol):
        self.yol = yol
        self.d = json.load(open(yol)) if os.path.exists(yol) else {"bitti": [], "parcalar": {}, "toplam_bayt": 0}

    def kaydet(self):
        tmp = self.yol + ".tmp"
        json.dump(self.d, open(tmp, "w"), indent=1)
        os.replace(tmp, self.yol)


def kaynak_isle(ad, parquet_yolu, cikti, mf, parca_mb, dogrulama, dog_hedef, nfc, min_uz=200, baslik=False):
    pdir = os.path.join(cikti, "parcalar")
    for eski in glob.glob(os.path.join(pdir, f"{ad}_*.bin")):   # yarım kalmış önceki deneme
        os.remove(eski)
    tampon, k, bayt, n, sayac = bytearray(), 0, 0, 0, 0
    yerel_tmp = "/content/_parca_tmp.bin" if os.path.isdir("/content") else os.path.join(cikti, "_parca_tmp.bin")

    def bosalt():
        nonlocal tampon, k, bayt
        if not tampon:
            return
        hedef = os.path.join(pdir, f"{ad}_{k:03d}.bin")
        with open(yerel_tmp, "wb") as f:
            f.write(tampon)
        shutil.copyfile(yerel_tmp, hedef + ".tmp")
        os.replace(hedef + ".tmp", hedef)
        bayt += len(tampon); k += 1; tampon = bytearray()

    pf = pq.ParquetFile(parquet_yolu)
    kolonlar = ["title", "text"] if baslik else ["text"]
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=kolonlar)
        metinler = tbl.column("text").to_pylist()
        basliklar = tbl.column("title").to_pylist() if baslik else None
        for i, t in enumerate(metinler):
            if not t or len(t) < min_uz:
                continue
            t = temizle(unicodedata.normalize("NFC", t) if nfc else t)
            if baslik:
                t = basliklar[i] + "\n\n" + t
            kayit = t.encode("utf-8") + b"\x00"
            sayac += 1
            if sayac % 250 == 0 and len(dogrulama) < dog_hedef:   # tutulan doğrulama belgesi
                dogrulama.extend(kayit); continue
            tampon.extend(kayit); n += 1
            if len(tampon) >= parca_mb * 1e6:
                bosalt()
        if rg % 50 == 0:
            yaz(f"  {ad}: rg {rg}/{pf.num_row_groups}, {n} belge, {(bayt + len(tampon))/1e9:.2f} GB")
    bosalt()
    mf.d["parcalar"][ad] = k
    mf.d["toplam_bayt"] += bayt
    mf.d["bitti"].append(ad)
    mf.kaydet()
    yaz(f"KAYNAK TAMAM {ad}: {n} belge, {bayt/1e9:.2f} GB, {k} parça | toplam {mf.d['toplam_bayt']/1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--hedef_gb", type=float, default=14)
    ap.add_argument("--parca_mb", type=int, default=512)
    ap.add_argument("--indirme", default="/content/hf_indirme")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.cikti, "parcalar"), exist_ok=True)
    os.makedirs(a.indirme, exist_ok=True)
    mf = Manifest(os.path.join(a.cikti, "manifest.json"))
    dog_yol = os.path.join(a.cikti, "dogrulama.bin")
    dogrulama = bytearray(open(dog_yol, "rb").read()) if os.path.exists(dog_yol) else bytearray()
    dog_hedef = 8_000_000

    kaynaklar = [(f"wiki{i}", repo, dosya, True) for i, (repo, dosya) in enumerate(WIKI)]
    kaynaklar += [(f"fw{j:03d}", FW_REPO, f"data/tur_Latn/train/000_{j:05d}.parquet", False) for j in range(30)]
    for ad, repo, dosya, wiki in kaynaklar:
        if mf.d["toplam_bayt"] >= a.hedef_gb * 1e9:
            break
        if ad in mf.d["bitti"]:
            continue
        for deneme in range(5):
            try:
                yaz(f"indiriliyor {ad}: {dosya}")
                p = hf_hub_download(repo, dosya, repo_type="dataset", local_dir=a.indirme)
                once = len(dogrulama)
                kaynak_isle(ad, p, a.cikti, mf, a.parca_mb, dogrulama, dog_hedef, nfc=wiki, baslik=wiki)
                if len(dogrulama) != once:
                    with open(dog_yol + ".tmp", "wb") as f:
                        f.write(dogrulama)
                    os.replace(dog_yol + ".tmp", dog_yol)
                os.remove(p)
                break
            except Exception as e:
                yaz(f"HATA {ad} (deneme {deneme+1}/5): {e!r}")
                time.sleep(30 * (deneme + 1))
        else:
            yaz(f"{ad} atlandi (5 deneme basarisiz)")
    mf.d["hazir"] = True
    mf.kaydet()
    yaz(f"VERI HAZIR: {mf.d['toplam_bayt']/1e9:.2f} GB, dogrulama {len(dogrulama)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
