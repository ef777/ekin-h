"""EKIN_Colab.ipynb üretir: tüm kod (ekin/ + colab betikleri) not defterine gömülür, tek dosya yüklemek yeter.

  python colab/notebook_yap.py
"""
import os, json, base64, zlib

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOSYALAR = {
    "ekin/__init__.py": os.path.join(KOK, "ekin", "__init__.py"),
    "ekin/gdn.py": os.path.join(KOK, "ekin", "gdn.py"),
    "ekin/model.py": os.path.join(KOK, "ekin", "model.py"),
    "colab_veri.py": os.path.join(KOK, "colab", "colab_veri.py"),
    "colab_egit.py": os.path.join(KOK, "colab", "colab_egit.py"),
    "ek_etiket.py": os.path.join(KOK, "colab", "ek_etiket.py"),
}


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def kod(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


paket = {ad: base64.b64encode(zlib.compress(open(yol, "rb").read(), 9)).decode() for ad, yol in DOSYALAR.items()}

hucreler = [
    md("""
# EKİN-H — Colab eğitimi (tokenizer'sız Türkçe dil modeli)

H-Net dinamik bölütleme + Gated DeltaNet/kapılı attention hibrit + mHC + MTP + Muon. ~205M parametre (A100), ~261M (H100).

**Kullanım:** Çalışma zamanı → *Çalışma zamanı türünü değiştir* → **A100** (varsa H100). Sonra *Tümünü çalıştır*.

**Kopma olursa:** Yeniden bağlan ve yine *Tümünü çalıştır*. Veri hazırlığı kaldığı kaynaktan, eğitim son checkpoint'ten (en fazla 20 dk kayıp) ve **kalan süreden** devam eder. Toplam eğitim süresi oturumlar boyunca sayılır.

Her şey Google Drive'da `MyDrive/ekin_colab/` altında durur: `veri/` (metin parçaları), `kosu_v3/` (checkpoint, log, sonuç).
"""),
    md("## 1) Ayarlar"),
    kod("""
SAAT = 8          # toplam eğitim süresi (oturumlar arası toplanır)
VERI_GB = 14      # hedef veri miktarı (Vikipedi + FineWeb-2 Türkçe)
AYAR = "otomatik" # otomatik | a100 | h100 | demo
ANA = "/content/drive/MyDrive/ekin_colab"
"""),
    md("## 2) Kurulum: Drive, GPU kontrolü, paketler"),
    kod("""
import os, sys, json, subprocess, time
from google.colab import drive
drive.mount("/content/drive")
VERI, KOSU, KOD = f"{ANA}/veri", f"{ANA}/kosu_v3", "/content/ekin_kod"   # v3: hızlı A100 sürümü
for d in (VERI, KOSU, KOD):
    os.makedirs(d, exist_ok=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "pyarrow", "huggingface_hub", "einops"], check=False)
r = subprocess.run([sys.executable, "-m", "pip", "-q", "install", "flash-linear-attention"], capture_output=True, text=True)
print("fla kurulumu:", "tamam" if r.returncode == 0 else "BASARISIZ (torch cekirdegi kullanilacak)\\n" + r.stderr[-500:])
"""),
    md("## 3) Kod dosyaları (gömülü)"),
    kod("import base64, zlib, os\nPAKET = " + json.dumps(paket, indent=0) + """
for ad, veri in PAKET.items():
    yol = os.path.join(KOD, ad)
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    open(yol, "wb").write(zlib.decompress(base64.b64decode(veri)))
print("yazildi:", list(PAKET))
"""),
    md("## 4) Veri hazırlığı (arka planda)\nEğitim en az 2 GB hazır olunca başlar; veri hazırlığı arka planda sürer, yeni parçalar eğitime kendiliğinden eklenir."),
    kod("""
mf = f"{VERI}/manifest.json"
hazir = os.path.exists(mf) and json.load(open(mf)).get("hazir", False)
calisan = subprocess.run(["pgrep", "-f", "colab_veri.py"], capture_output=True, text=True).stdout.strip()
if hazir:
    print("veri zaten hazir:", json.load(open(mf))["toplam_bayt"] / 1e9, "GB")
elif calisan:
    print("veri hazirligi zaten calisiyor, pid", calisan)
else:
    veri_p = subprocess.Popen([sys.executable, "-u", f"{KOD}/colab_veri.py", "--cikti", VERI, "--hedef_gb", str(VERI_GB)],
                              stdout=open(f"{ANA}/veri_log.txt", "a"), stderr=subprocess.STDOUT,
                              env=dict(os.environ, HF_HUB_DISABLE_XET="1"))
    print("veri hazirligi basladi, pid", veri_p.pid, "| log:", f"{ANA}/veri_log.txt")
"""),
    md("## 5) Eğitim (gözetmen)\nEkran 20 saniyede bir yenilenir. Çökerse yeniden başlatır; fla sorun çıkarırsa kendi GDN çekirdeğine geçer; aynı hata hızlı hızlı 3 kez tekrarlarsa durur (boşa birim yakmaz)."),
    kod("""
from IPython.display import clear_output
env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR="/content/inductor_cache", TRITON_CACHE_DIR="/content/triton_cache",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
torch_gdn, hizli_hata, son_satirlar = False, 0, []
for deneme in range(1, 21):
    if os.path.exists(f"{KOSU}/BITTI"):
        print("EGITIM TAMAMLANDI"); break
    e = dict(env, EKIN_TORCH_GDN="1") if torch_gdn else env
    son_satirlar.append(f"### egitim sureci baslatiliyor (deneme {deneme}, GDN: {'torch' if torch_gdn else 'fla'})")
    t0 = time.time(); son_goster = 0
    p = subprocess.Popen([sys.executable, "-u", f"{KOD}/colab_egit.py", "--kosu", KOSU, "--veri", VERI,
                          "--saat", str(SAAT), "--ayar", AYAR], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=e, cwd=KOD)
    hata_metni = []
    for satir in p.stdout:
        satir = satir.rstrip()
        hata_metni = (hata_metni + [satir])[-200:]
        if satir.startswith("[") or satir.startswith("###") or "Error" in satir:
            son_satirlar = (son_satirlar + [satir])[-40:]
        if time.time() - son_goster > 20:
            clear_output(wait=True); print("\\n".join(son_satirlar)); son_goster = time.time()
    kod_ = p.wait()
    metin = "\\n".join(hata_metni)
    son_satirlar += [l for l in hata_metni[-6:] if l not in son_satirlar] + [f"### surec bitti, kod={kod_}"]
    clear_output(wait=True); print("\\n".join(son_satirlar[-50:]))
    if os.path.exists(f"{KOSU}/BITTI") or kod_ == 3:
        break
    bellek = "out of memory" in metin.lower()
    if not torch_gdn and not bellek and ("CompilationError" in metin or "fla/ops" in metin):
        torch_gdn = True
        print("### fla/Triton hatasi -> sonraki denemede kendi GDN cekirdegimiz kullanilacak")
    hizli_hata = hizli_hata + 1 if time.time() - t0 < 300 else 0
    if hizli_hata >= 3:
        print("### ayni hata hizlica 3 kez tekrarladi, DURDURULDU. Son satirlari Claude'a gonder."); break
    time.sleep(20)
"""),
    md("## 6) Sonuç ve ilerleme"),
    kod("""
s = f"{KOSU}/sonuc.json"
if os.path.exists(s):
    r = json.load(open(s)); print(json.dumps({k: v for k, v in r.items() if k != "gecmis"}, indent=1, ensure_ascii=False))
    for g in r["gecmis"]:
        print(g)
print(open(f"{KOSU}/log.txt", encoding="utf-8").read()[-6000:])
"""),
]

nb = {"cells": hucreler, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
yol = os.path.join(KOK, "colab", "EKIN_Colab.ipynb")
json.dump(nb, open(yol, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("yazildi:", yol, f"{os.path.getsize(yol)/1e3:.0f} KB")
