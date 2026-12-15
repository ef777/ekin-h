"""EKİN-H ile terminalde konuşma / metin sürdürme.
  python sohbet.py ekin_h_205m.safetensors [--dene "metin" "metin" ...]"""
import os, sys, time, codecs, json
os.environ.setdefault("EKIN_TORCH_GDN", "1")
import torch, torch.nn.functional as F
from ekin.model import EkinH, EkinAyar
DEV = "cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu"
if DEV == "xpu": torch.xpu.set_per_process_memory_fraction(0.3)     # A770'te ~5 GB; gerçek kullanım ~1.3 GB
PENCERE = 1024

def yukle(yol):
    from safetensors import safe_open
    with safe_open(yol, "pt") as f: ay = json.loads(f.metadata()["ayar"]); w = {k: f.get_tensor(k) for k in f.keys()}
    m = EkinH(EkinAyar(**{k: tuple(v) if isinstance(v, list) else v for k, v in ay.items()})).to(DEV).eval()
    m.load_state_dict(w); return m

@torch.no_grad()
def uret(m, x, n, S, TP, satirda_dur):
    """x'i (bayt listesi) yerinde uzatır, çıktıyı akıtır."""
    coz = codecs.getincrementaldecoder("utf-8")("replace"); bas = len(x)
    for _ in range(n):
        with torch.autocast(DEV, dtype=torch.bfloat16): lo = m(torch.tensor([x[-PENCERE:]], device=DEV))[0]
        lo = lo[0, -1].float().cpu()
        assert torch.isfinite(lo).all(), "model NaN verdi"
        p, ix = F.softmax(lo / S, -1).sort(descending=True)
        p = p.masked_fill(p.cumsum(-1) - p > TP, 0)
        b = int(ix[torch.multinomial(p, 1)])
        if b == 0 or (satirda_dur and b == 10 and len(x) - bas >= 20): break
        x.append(b); print(coz.decode(bytes([b])), end="", flush=True)
    print()

if __name__ == "__main__":
    m = yukle(sys.argv[1]); S, TP, N, konus = 0.7, 0.9, 300, True
    if "--dene" in sys.argv:
        torch.manual_seed(0)
        for t in sys.argv[sys.argv.index("--dene") + 1:]:
            t = t.replace("\\n", "\n"); print("\n###", t, "\n>>> ", end=""); t0 = time.time(); x = list(t.encode()); k = len(x)
            uret(m, x, 250, S, TP, False); print(f"[{(len(x)-k)/(time.time()-t0):.1f} bayt/sn]", flush=True)
        sys.exit()
    print("\nEKİN-H 205M hazır. Ham dil modeli: sohbet eğitimi almadı, saçmalaması normal.\n"
          "  /devam = yazdığın cümleyi sürdürür   /konus = forum cevabı gibi yazar   /sil = geçmişi unut\n"
          "  /sicaklik 0.5 = daha tutucu          Ctrl+C = cevabı kes                /cik = kapat")
    gecmis = []
    while True:
        try: s = input("\nSen : " if konus else "\nBaşlangıç : ").strip()
        except (EOFError, KeyboardInterrupt): break
        if not s: continue
        if s == "/cik": break
        if s == "/sil": gecmis = []; print("geçmiş silindi"); continue
        if s in ("/devam", "/konus"): konus = s == "/konus"; gecmis = []; print("mod:", s[1:]); continue
        if s.startswith("/sicaklik"):
            try: S = min(max(float(s.split()[1].replace(",", ".")), 0.05), 2.0); print("sıcaklık", S)
            except (IndexError, ValueError): print("örnek: /sicaklik 0.5")
            continue
        try:
            if konus:
                gecmis += list((s + "\n").encode()); print("EKİN: ", end="", flush=True)
                uret(m, gecmis, N, S, TP, True); gecmis.append(10)
            else:
                print("EKİN: " + s, end="", flush=True); uret(m, list(s.encode()), N, S, TP, False)
        except KeyboardInterrupt: print(" [kesildi]"); gecmis += [10] if konus else []
        except RuntimeError as e: print("\n[ekran kartı hatası, pencereyi kapatıp yeniden aç]", str(e)[:150]); gecmis = []
