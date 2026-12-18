"""Ön eğitim: süre bütçeli, kopunca kaldığı yerden sürer.
python egit.py <koşu klasörü> <parça klasörü> <tokenizer.ekt> <saat> [boy]"""
import glob
import json
import os
import sys
import time
import numpy as np
import torch
from ag import BOYLAR, LM, kaydet, uret
from ekintok import Tokenizer
CIHAZ = "cuda" if torch.cuda.is_available() else "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() and not os.environ.get("CPU") else "cpu"
KOSU, TOK, EKT, SAAT = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
BOY = sys.argv[5] if len(sys.argv) > 5 else "olc"
T, MIKRO, KAT = (1024, 16, 4) if CIHAZ == "cuda" else (256, 4, 2)
KAT = int(os.environ.get("KAT", KAT))
if os.environ.get("AZ_BELLEK"):
    MIKRO, KAT = MIKRO // 2, KAT * 2
if CIHAZ == "xpu":
    torch.xpu.set_per_process_memory_fraction(.5)
KAYIT_SN, OLC_SN = 1200, 1800
torch.set_float32_matmul_precision("high")
esit = getattr(torch, CIHAZ).synchronize if CIHAZ != "cpu" else lambda: None


def yaz(m):
    m = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(m, flush=True)
    with open(KOSU + "/log.txt", "a", encoding="utf-8") as f:
        f.write(m + "\n")


class Muon(torch.optim.Optimizer):
    def __init__(s, P, lr, momentum=.95):
        super().__init__(P, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(s):
        for gr in s.param_groups:
            for p in gr["params"]:
                st = s.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"].mul_(gr["momentum"]).add_(p.grad)
                X = p.grad.add(m, alpha=gr["momentum"])
                X = (X / (X.norm() + 1e-7)).to(torch.bfloat16 if CIHAZ != "cpu" else torch.float32)
                dik = X.shape[0] > X.shape[1]
                X = X.T if dik else X
                for _ in range(5):                                  # Newton-Schulz: tekil değerleri 1'e yaklaştırır
                    A = X @ X.T
                    X = 3.4445 * X + (-4.7750 * A + 2.0315 * (A @ A)) @ X
                X = X.T if dik else X
                p.add_(X.float(), alpha=-gr["lr"] * max(1.0, p.shape[0] / p.shape[1]) ** .5)


def kur(boy):
    torch.manual_seed(0)
    m = LM(V, *BOYLAR[boy], T=T).to(CIHAZ)
    mu = [p for p in m.b.parameters() if p.ndim == 2]
    di = [p for p in m.parameters() if id(p) not in {id(q) for q in mu}]
    O = [Muon(mu, lr=.015), torch.optim.AdamW(di, lr=2e-3, betas=(.9, .98), weight_decay=0, fused=CIHAZ == "cuda")]
    for o in O:
        for g in o.param_groups:
            g["lr0"] = g["lr"]
    return m, (torch.compile(m) if CIHAZ == "cuda" and not os.environ.get("DERLEME_YOK") else m), O


def adimla(m, O, X, carpan):
    for o in O:
        for g in o.param_groups:
            g["lr"] = g["lr0"] * carpan
    top = 0
    for x in X.split(MIKRO):
        with torch.autocast(CIHAZ, dtype=torch.bfloat16, enabled=CIHAZ != "cpu"):
            k = m(x[:, :-1], x[:, 1:]).mean() / KAT
        k.backward()
        top = top + k.detach()
    gn = torch.nn.utils.clip_grad_norm_([p for o in O for g in o.param_groups for p in g["params"]], 1.0)
    if torch.isfinite(gn):
        for o in O:
            o.step()
    for o in O:
        o.zero_grad(set_to_none=True)
    return top, gn


t = Tokenizer(EKT)
V = len(t)
assert V < 65536 and t.kodla("\1a\2\0")[0] == 1
D, W = [], []
for y in sorted(glob.glob(TOK + "/*.npy")):
    a = np.load(y)
    D.append(a)
    if os.path.basename(y).startswith("wiki"):
        W.append((sum(map(len, D[:-1])), len(a)))
D = np.concatenate(D)
blok = np.arange(len(D) // (T + 1)) * (T + 1)
ek = [np.arange(b, b + n - T - 1, T + 1) for b, n in W]             # Vikipedi iki kez (ikincisi kaymış pencerelerle)
blok = np.concatenate([blok] + ek)
np.random.default_rng(0).shuffle(blok)
yaz(f"veri {len(D) / 1e6:.0f} M parça, {len(blok)} pencere | {CIHAZ} {torch.cuda.get_device_name() if CIHAZ == 'cuda' else ''} | torch {torch.__version__}")
B = MIKRO * KAT


def yigin(i):
    s = blok[np.arange(i * B, (i + 1) * B) % len(blok)]
    x = torch.from_numpy(D[s[:, None] + np.arange(T + 1)].astype(np.int64))
    return x.pin_memory().to(CIHAZ, non_blocking=True) if CIHAZ == "cuda" else x.to(CIHAZ)


durum = json.load(open(KOSU + "/durum.json")) if os.path.exists(KOSU + "/durum.json") else None
if durum:
    BOY = durum["boy"]
elif BOY == "olc":                                                   # gerçek hız ölçülür, bütçeye uyan en büyük boy seçilir
    m, c, O = kur("150M")
    for i in range(30):
        if i == 10:
            esit()
            s = time.time()
        k, _ = adimla(c, O, yigin(i), .01)
    esit()
    hiz, P = 20 * B * T / (time.time() - s), {}
    for b in ("100M", "150M", "190M", "270M"):
        d, n, _ = BOYLAR[b]
        P[b] = (V * d + 12 * n * d * d) / 1e6
    g = lambda b: hiz * ((BOYLAR[b][1] * BOYLAR[b][0] ** 2 + V * BOYLAR[b][0] / 12) / (BOYLAR["150M"][1] * 768 ** 2 + V * 64))**-1 * SAAT * 3600 / 1e6
    BOY = next((b for b in ("270M", "190M", "150M") if g(b) >= 11 * P[b]), "100M")
    yaz(f"150M hızı {hiz / 1e3:.0f} bin parça/sn -> " + ", ".join(f"{b}: {g(b) / P[b]:.0f} parça/parametre" for b in P) + f" | seçilen {BOY}")
    del m, c, O, k
    import gc
    gc.collect()
    if CIHAZ == "cuda":
        torch.cuda.empty_cache()
m, c, O = kur(BOY)
adim, gecen, egri = 0, 0.0, []
for d in ([durum["son"], durum.get("once")] if durum else []):
    try:
        q = torch.load(f"{KOSU}/{d}", map_location="cpu", weights_only=False)
        m.load_state_dict(q["m"])
        for o, z in zip(O, q["o"]):
            o.load_state_dict(z)
        adim, gecen, egri = q["adim"], q["gecen"], q["egri"]
        break
    except Exception as e:
        yaz(f"{d} okunamadı: {e!r}")
yaz(f"{'DEVAM' if adim else 'BAŞLADI'}: {BOY}, {sum(p.numel() for p in m.parameters()) / 1e6:.0f} M parametre, adım {adim}, {gecen / 3600:.2f}/{SAAT} saat")
dog = open(KOSU + "/dogrulama.bin", "rb").read()[:1_000_000].split(b"\0") if os.path.exists(KOSU + "/dogrulama.bin") else []
dog = [x.decode("utf-8", "ignore") for x in dog if len(x) > 200]
Z = np.concatenate([np.concatenate([[0], z]) for z in t.toplu(dog)]).astype(np.int64) if dog else D[-200000:].astype(np.int64)
Z = Z[:len(Z) // (T + 1) * (T + 1)].reshape(-1, T + 1)[:len(Z) // (T + 1) // MIKRO * MIKRO or None]
Zb = len(t.coz_bayt(Z[:, 1:].flatten()))


def olc():
    with torch.no_grad(), torch.autocast(CIHAZ, dtype=torch.bfloat16, enabled=CIHAZ != "cpu"):
        n = sum(float(c(x[:, :-1], x[:, 1:]).float().sum()) for x in torch.from_numpy(Z).to(CIHAZ).split(MIKRO))
    return n / np.log(2) / Zb


def sakla():
    """iki dosya dönüşümlü: yazarken kopsa da öteki sağlam kalır"""
    global durum
    ad = "ara_b.pt" if durum and durum["son"] == "ara_a.pt" else "ara_a.pt"
    torch.save(dict(m=m.state_dict(), o=[o.state_dict() for o in O], adim=adim, gecen=gecen, egri=egri), f"{KOSU}/{ad}")
    durum = dict(boy=BOY, son=ad, once=durum["son"] if durum else None, adim=adim, saat=gecen / 3600)
    json.dump(durum, open(KOSU + "/durum.tmp", "w"))
    os.replace(KOSU + "/durum.tmp", KOSU + "/durum.json")


son_k = son_o = t0 = son = time.time()
ISINMA = False
kotu = 0
while gecen < SAAT * 3600:
    u = gecen / (SAAT * 3600)
    k, gn = adimla(c, O, yigin(adim), min((adim + 1) / 300, 1) * (1 if u < .4 else max(.01, (1 - u) / .6)))
    adim += 1
    if not ISINMA:                                                   # derleme süresi bütçeden düşülmez
        float(k)
        son, ISINMA = time.time(), True
        continue
    if adim % 10 == 0:
        k_, gn_ = float(k), float(gn)
        s = time.time()
        gecen, dt, son = gecen + s - son, s - son, s
        kotu = 0 if np.isfinite(gn_) else kotu + 1
        if kotu >= 5:
            yaz("!! gradyan bozuldu, son kayıttan dönülecek")
            sys.exit(4)
        if adim % (100 if CIHAZ == "cuda" else 20) == 0:
            yaz(f"adım {adim} | {gecen / 3600:.2f}/{SAAT} sa | kayıp {k_:.3f} | gn {gn_:.2f} | {adim * B * T / 1e9:.2f} milyar parça ({adim * B / len(blok):.2f} tur) | {10 * B * T / dt / 1e3:.0f} bin parça/sn")
        if s - son_o > OLC_SN or gecen >= SAAT * 3600:
            egri.append((adim, round(gecen / 3600, 3), round(float(olc()), 4)))
            yaz(f"== DOĞRULAMA {egri[-1][2]} bit/bayt (düşük iyi)")
            for b in ("Türkiye'nin en büyük gölü", "Bir gün küçük kız"):
                yaz("   > " + b + t.coz(list(uret(m, [0] + list(t.kodla(b)), 40))).replace("\n", " "))
            son_o = son = time.time()
        if s - son_k > KAYIT_SN:
            sakla()
            son_k = son = time.time()
sakla()
kaydet(m, KOSU + "/taban.pt", bilgi=dict(boy=BOY, adim=adim, parca=adim * B * T, egri=egri))
yaz(f"=== ÖN EĞİTİM BİTTİ: {adim} adım, {adim * B * T / 1e9:.2f} milyar parça, doğrulama {egri[-1][2]}")
