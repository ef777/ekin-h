"""EKIN_Colab_KOK.ipynb: biten 205M modelin bölücüsünü kök/ek yönlendirmesiyle ince ayarlar. Kurulum/gözetmen hücreleri notebook_yap.py'den."""
import os, sys, json, ast
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import notebook_yap as N
N.DOSYALAR.update({"ek_etiket.py": os.path.join(N.KOK, "colab", "ek_etiket.py"), "ek_sozluk.tsv": os.path.join(N.KOK, "colab", "ek_sozluk.tsv")})
import base64, zlib
paket = {ad: base64.b64encode(zlib.compress(open(y, "rb").read(), 9)).decode() for ad, y in N.DOSYALAR.items()}
def al(i): return "".join(N.hucreler[i]["source"])
def deg(s, *c):
    for a, b in c:
        assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    return s
kodlar = [i for i, h in enumerate(N.hucreler) if h["cell_type"] == "code"]
ayar, kurulum, pk, veri, egit, sonuc = kodlar
H = [
 N.md("""# EKİN-H — kök düzeltme ince ayarı
`kosu_v3/ekin_model.pt` (biten 205M model) üzerinden başlar. Bölücüyü kelime başlarına (aşama-2) ve ek sınırlarına (aşama-1) hafifçe yönlendirir.

**A100** seç → *Tümünü çalıştır*. Kopma olursa yine *Tümünü çalıştır*: kaldığı yerden sürer. Eski model değişmez; yeni sonuçlar `MyDrive/ekin_colab/kosu_kok_v1/` altında. **Bitince GPU'yu kendisi kapatır.**"""),
 N.kod(deg(al(ayar), ("SAAT = 8 ", "SAAT = 2 ")) + '\nBITINCE_KAPAT = True   # eğitim bitince GPU oturumunu kapat (birim yakmasın)\n'),
 N.kod(deg(al(kurulum), ("kosu_v3", "kosu_kok_v1"), ("# v3: hızlı A100 sürümü", "# kök düzeltme koşusu")) +
   '\nILK = f"{ANA}/kosu_v3/ekin_model.pt"\nassert os.path.exists(ILK), "Biten model bulunamadi: " + ILK\nprint("baslangic modeli:", ILK, round(os.path.getsize(ILK)/1e6), "MB")\n'),
 N.kod("import base64, zlib, os\nPAKET = " + json.dumps(paket, indent=0) + al(pk)[al(pk).rindex("\nfor ad, veri in PAKET"):]),
 N.kod(al(veri)),
 N.kod(deg(al(egit), ('"--saat", str(SAAT), "--ayar", AYAR]', '''"--saat", str(SAAT), "--ayar", AYAR,
                          "--ilk", ILK, "--sozluk", f"{KOD}/ek_sozluk.tsv", "--N1", "4.5", "--N2", "1.7",
                          "--lr_muon", "0.008", "--lr_adam", "0.0008", "--isinma_adim", "150",
                          "--deger_dk", "15", "--kayit_dk", "15"]'''))),
 N.kod(al(sonuc)),
 N.kod('''if BITINCE_KAPAT and os.path.exists(f"{KOSU}/BITTI"):
    drive.flush_and_unmount()
    from google.colab import runtime
    runtime.unassign()
'''),
]
for h in H:
    if h["cell_type"] == "code": ast.parse("".join(h["source"]))
nb = dict(N.nb, cells=H); yol = os.path.join(N.KOK, "colab", "EKIN_Colab_KOK.ipynb")
json.dump(nb, open(yol, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("yazildi:", yol, round(os.path.getsize(yol) / 1e6, 2), "MB")
