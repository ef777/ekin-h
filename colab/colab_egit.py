"""Colab EKİN-H eğitimi — hataya dayanıklı, TOPLAM süre bütçeli, kaldığı yerden devam eder.

  python colab_egit.py --kosu /content/drive/MyDrive/ekin_colab/kosu --veri /content/drive/MyDrive/ekin_colab/veri --saat 8

- Süre bütçesi oturumlar arası toplanır (checkpoint'te "gecen" saniye). Kopma olursa kalan süreden devam.
- Her --kayit_dk dakikada Drive'a checkpoint: model + optimizer + adım + RNG + batch ayarı (son.pt, bir öncekisi onceki.pt).
- Bellek yetmezse: önce aktivasyon checkpoint açılır, sonra mikro-batch yarıya iner (gradyan biriktirme ile etkin batch korunur).
- Art arda NaN: son checkpoint'e dönülür, öğrenme oranı yarıya indirilir.
- Veri hazırlığı arka planda sürerken yeni parçalar her değerlendirmede eklenir.
- Bitince kosu/BITTI dosyası yazılır; gözetmen hücresi bunu görünce durur.
"""
import os, sys, time, math, json, argparse, random, glob, shutil, traceback
import numpy as np
import torch
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64
import torch.nn.functional as F

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOK)
from ekin.model import EkinH, EkinAyar, Asama, CKPT, Blok, MHCAlt, SwiGLU
from ekin import gdn as gdn_mod
import ekin.model as ekin_model
from ek_etiket import Etiketleyici, KELIME

DEV = os.environ.get("EKIN_DEV", "cuda")   # yerel test: EKIN_DEV=cpu
CUDA = DEV == "cuda"
YEREL = "/content/ekin_yerel" if os.path.isdir("/content") else os.path.join(KOK, "_yerel")

AYARLAR = {
    # ~205M: A100 için (8 saatte ~6-14 GB bayt)
    "a100": dict(d=(384, 768, 1024), n_bas=(6, 12, 16), n_kod=(2, 2), n_coz=(2, 2), ana_katman=12),
    # ~261M: H100 için
    "h100": dict(d=(384, 768, 1024), n_bas=(6, 12, 16), n_kod=(2, 2), n_coz=(2, 2), ana_katman=16),
    # ~55M: A770 demosuyla aynı (L4/T4 veya test)
    "demo": dict(),
    # ~1M: yalnız uçtan uca test (CPU)
    "mini": dict(d=(64, 128, 128), n_bas=(1, 2, 2), n_kod=(1, 1), n_coz=(1, 1), ana_katman=4),
}


# ----------------------------------------------------------------------------- Muon
@torch.no_grad()
def ns5(G, adim=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(adim):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tr else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            for p in gr["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p, dtype=torch.float32)
                m = st["m"]
                m.mul_(gr["momentum"]).add_(p.grad.float())
                g = p.grad.float().add(m, alpha=gr["momentum"])
                u = ns5(g) * max(1.0, p.size(0) / p.size(1)) ** 0.5
                if gr["wd"]:
                    p.mul_(1 - gr["lr"] * gr["wd"])
                p.add_(u.to(p.dtype), alpha=-gr["lr"])


def optimizerler(model, lr_muon, lr_adam):
    def carpan(ad):
        if ad.startswith("govde.ic.ic."):
            return 1.0
        if ad.startswith("govde.ic."):
            return 1.5
        if ad.startswith("govde.") or ad.startswith("mtp"):
            return 2.0
        return 1.0
    adam_haric = ("gom", "bas.", "yon.", "din", "art.")
    gm, ga = {}, {}
    for ad, p in model.named_parameters():
        if not p.requires_grad:
            continue
        c = carpan(ad)
        (gm if (p.ndim == 2 and not any(h in ad for h in adam_haric)) else ga).setdefault(c, []).append(p)
    om = Muon([{"params": ps, "lr": lr_muon * c, "lr0": lr_muon * c} for c, ps in sorted(gm.items())])
    oa = torch.optim.AdamW([{"params": ps, "lr": lr_adam * c, "lr0": lr_adam * c} for c, ps in sorted(ga.items())],
                           betas=(0.9, 0.95), weight_decay=0.0, eps=1e-10, fused=CUDA)
    return [om, oa]


def lr_carpani(oran, isinma=0.02, sonum=0.2):
    if oran < isinma:
        return max(oran / isinma, 0.05)
    if oran > 1 - sonum:
        return max(0.0, (1 - oran) / sonum)
    return 1.0


def derleme_kur(model):
    """Blok'lar + mHC içindeki SwiGLU'lar derlenir (A770'te güvenli bulunan yol; CUDA'da da yeterli)."""
    mhc_ici = {id(m.f) for m in model.modules() if isinstance(m, MHCAlt)}
    for m in model.modules():
        if isinstance(m, Blok):
            m._f_ham = m._f; m._f_der = torch.compile(m._f, dynamic=True); m._f = m._f_der
        elif isinstance(m, SwiGLU) and id(m) in mhc_ici:
            m._fw_ham = m.forward; m._fw_der = torch.compile(m.forward, dynamic=True); m.forward = m._fw_der


def _derleme_testi(eager_fn, der_fn, girdiler, ad, yaz):
    """Derlenmiş ve normal sürümün ileri+geri sonucunu karşılaştır; NaN/sapma varsa derlemeyi kullanma."""
    try:
        sonuc = []
        for fn in (eager_fn, der_fn):
            xs = [g.detach().clone().requires_grad_(g.is_floating_point()) for g in girdiler]
            with torch.autocast(DEV, dtype=torch.bfloat16):
                o = fn(*xs)
            o.float().square().mean().backward()
            sonuc.append((o.float().detach(), [x.grad.float() for x in xs if x.grad is not None]))
        (o1, g1), (o2, g2) = sonuc
        tamam = bool(torch.isfinite(o2).all()) and all(bool(torch.isfinite(g).all()) for g in g2)
        h_o = ((o1 - o2).abs().max() / (o1.abs().max() + 1e-6)).item()
        h_g = max(((a - b).abs().max() / (a.abs().max() + 1e-6)).item() for a, b in zip(g1, g2)) if g1 else 0.0
        tamam = tamam and h_o < 5e-2 and h_g < 1e-1
        yaz(f"   derleme testi {ad}: {'TAMAM' if tamam else 'RED'} (ileri {h_o:.1e}, geri {h_g:.1e})")
        return tamam
    except Exception as e:
        yaz(f"   derleme testi {ad}: HATA {e!r:.200} -> derlenmeyecek")
        return False


def derleme_kur_cuda(model, yaz):
    """A100: Blok + (test geçerse) MHCAlt'ın tamamı + ema_tarama derlenir."""
    import ekin.model as em
    torch.manual_seed(123)
    mhc = next((m for m in model.modules() if isinstance(m, MHCAlt)), None)
    mhc_ok = False
    if mhc is not None:
        n, dd = mhc.n, mhc.norm.w.shape[0] if hasattr(mhc.norm, "w") else mhc.norm.weight.shape[0]
        X = torch.randn(2, 128, n, dd, device=DEV)
        mhc_ok = _derleme_testi(mhc._f, torch.compile(mhc._f, dynamic=True), [X], "mHC (Sinkhorn dahil)", yaz)
    for m in model.modules():
        if isinstance(m, Blok) or (isinstance(m, MHCAlt) and mhc_ok):
            m._f_ham = m._f; m._f_der = torch.compile(m._f, dynamic=True); m._f = m._f_der
    if not mhc_ok:
        mhc_ici = {id(m.f) for m in model.modules() if isinstance(m, MHCAlt)}
        for m in model.modules():
            if isinstance(m, SwiGLU) and id(m) in mhc_ici:
                m._fw_ham = m.forward; m._fw_der = torch.compile(m.forward, dynamic=True); m.forward = m._fw_der
    ema_der = torch.compile(em.ema_tarama, dynamic=True)
    x = torch.randn(2, 300, 384, device=DEV); P = torch.rand(2, 300, device=DEV)
    if _derleme_testi(em.ema_tarama, ema_der, [x, P], "EMA tarama", yaz):
        em.ema_tarama = ema_der


def derleme(model, acik):
    for m in model.modules():
        if hasattr(m, "_f_der"):
            m._f = m._f_der if acik else m._f_ham
        if hasattr(m, "_fw_der"):
            m.forward = m._fw_der if acik else m._fw_ham


# ----------------------------------------------------------------------------- veri
class ParcaVeri:
    """Drive'daki parçaları yerel diske kopyalar; boyutla orantılı rastgele pencere örnekler."""

    def __init__(self, veri_dir, L):
        self.veri_dir, self.L = veri_dir, L
        self.yerel = os.path.join(YEREL, "parcalar")
        os.makedirs(self.yerel, exist_ok=True)
        self.parcalar, self.bilinen = [], set()

    def tazele(self):
        for p in sorted(glob.glob(os.path.join(self.veri_dir, "parcalar", "*.bin"))):
            ad = os.path.basename(p)
            if ad in self.bilinen:
                continue
            try:
                y = os.path.join(self.yerel, ad)
                if not os.path.exists(y) or os.path.getsize(y) != os.path.getsize(p):
                    shutil.copyfile(p, y + ".tmp"); os.replace(y + ".tmp", y)
                v = np.memmap(y, dtype=np.uint8, mode="r")
                if len(v) > self.L + 16:
                    self.parcalar.append(v); self.bilinen.add(ad)
            except Exception as e:
                print(f"   parça okunamadı {ad}: {e!r}", flush=True)
        n = np.array([len(v) for v in self.parcalar], dtype=np.float64)
        self.p = n / n.sum() if len(n) else None
        return int(n.sum()) if len(n) else 0

    def yigin(self, B):
        sec = np.random.choice(len(self.parcalar), B, p=self.p)
        satir = []
        for s in sec:
            v = self.parcalar[s]
            i = np.random.randint(0, len(v) - self.L - 3)
            satir.append(v[i:i + self.L + 2])
        return torch.from_numpy(np.stack(satir).astype(np.int64)).to(DEV, non_blocking=True)


# ----------------------------------------------------------------------------- değerlendirme
@torch.no_grad()
def degerlendir(model, dog, L=4096, max_bayt=2_000_000, B=8):
    v = dog[:max_bayt]
    n = (len(v) - 1) // L
    nats, sayi = 0.0, 0
    model.eval()
    for s in range(0, n, B):
        idx = range(s, min(n, s + B))
        x = torch.from_numpy(np.stack([v[i * L:i * L + L + 1] for i in idx]).astype(np.int64)).to(DEV)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            logit, _, _ = model(x[:, :-1])
        nats += F.cross_entropy(logit.float().reshape(-1, 256), x[:, 1:].reshape(-1), reduction="sum").item()
        sayi += x[:, 1:].numel()
    model.train()
    return nats / sayi / math.log(2)


@torch.no_grad()
def sinirlar(model, b):
    """Tek metin için (bayt sınırları, aşama-1 parçalarının sınırları)."""
    kayit, hooks = [], []
    for m in model.modules():
        if isinstance(m, Asama):
            hooks.append(m.yon.register_forward_hook(lambda mod, i, o: kayit.append(o[1][0].cpu())))
    x = torch.tensor([list(b)], device=DEV)
    model.eval()
    try:
        with torch.autocast(DEV, dtype=torch.bfloat16):
            model(x)
    finally:
        model.train()
        for h in hooks:
            h.remove()
    return kayit[0], (kayit[1] if len(kayit) > 1 else None)


def bolutle(model, metin):
    b = metin.encode("utf-8")
    b0, b1 = sinirlar(model, b)
    pos0 = torch.nonzero(b0).flatten().tolist()
    kelime = {pos0[j] for j, s in enumerate(b1[:len(pos0)].tolist()) if s} if b1 is not None else set()
    out = bytearray()
    for i, by in enumerate(b):
        if i > 0 and i in kelime:
            out += " ‖ ".encode()
        elif i > 0 and b0[i]:
            out += b"|"
        out.append(by)
    return out.decode("utf-8", "replace")


def parca_istatistik(model, dog, n_belge=40, max_bayt=3000):
    """Kelime başına parça sayısı: Bilge'nin 1.53 token/kelime değeriyle doğrudan kıyas için."""
    belgeler = [d for d in bytes(dog[:4_000_000]).split(b"\x00") if len(d) > 300][:n_belge]
    k, p1, p2 = 0, 0, 0
    for d in belgeler:
        d = d[:max_bayt]
        d = d.decode("utf-8", "ignore").encode("utf-8")
        b0, b1 = sinirlar(model, d)
        k += len(d.decode("utf-8").split())
        p1 += int(b0.sum())
        p2 += int(b1.sum()) if b1 is not None else 0
    return p1 / max(k, 1), p2 / max(k, 1)


@torch.no_grad()
def uret(model, onek, n=250, sicaklik=0.8, L=4096):
    x = list(onek.encode("utf-8"))
    model.eval()
    for _ in range(n):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            logit, _, _ = model(torch.tensor([x[-L:]], device=DEV))
        nx = torch.multinomial(F.softmax(logit[0, -1].float() / sicaklik, -1), 1).item()
        if nx == 0:
            break
        x.append(nx)
    model.train()
    return bytes(x).decode("utf-8", "replace")


ONEKLER = ["Türkiye Cumhuriyeti'nin başkenti", "Arkadaşlar merhaba, bilgisayarım dün akşamdan beri",
           "Osmanlı İmparatorluğu'nun kuruluşu", "Evlerimizden çıkıp"]
BOLUTLE = ["Evlerimizden çıkıp İstanbul'daki arkadaşlarımızla buluştuk.",
           "Çekoslovakyalılaştıramadıklarımızdanmışsınız.",
           "Bilgisayarım açılmıyor, ekran kartını değiştirmem gerekiyor mu?"]


# ----------------------------------------------------------------------------- GDN çekirdek seçimi
def gdn_sec(yaz):
    """fla (Triton, hızlı) doğru sonuç veriyorsa onu kullan; yoksa kendi torch çekirdeğimize düş."""
    if os.environ.get("EKIN_TORCH_GDN") == "1":
        yaz("GDN: torch çekirdeği (zorlandı)"); return
    f = gdn_mod.fla_var()
    if not f:
        os.environ["EKIN_TORCH_GDN"] = "1"; yaz("GDN: fla yok -> torch çekirdeği"); return
    try:
        torch.manual_seed(1)
        B, H, L, d = 2, 4, 256, 64
        q = F.normalize(torch.randn(B, L, H, d, device=DEV), dim=-1)
        k = F.normalize(torch.randn(B, L, H, d, device=DEV), dim=-1)
        v = torch.randn(B, L, H, d, device=DEV)
        g = -torch.rand(B, L, H, device=DEV) * 0.5
        beta = torch.rand(B, L, H, device=DEV)
        # eğitimdeki gibi karışık tipler: q/k/v bf16, beta fp32 (sigmoid(.float())), g fp32
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        qs, ks, vs = [t.clone().requires_grad_() for t in (q, k, v)]
        o_f = gdn_mod.gdn(qs, ks, vs, g, beta)
        o_f.sum().backward()
        qt, kt, vt = [t.clone().requires_grad_() for t in (q, k, v)]
        o_t = gdn_mod.gdn(qt.float(), kt.float(), vt.float(), g, beta, zorla_torch=True)
        o_t.sum().backward()
        h_o = (o_f.float() - o_t.float()).abs().max().item()
        h_g = max((a.grad.float() - b.grad.float()).abs().max().item() for a, b in ((qs, qt), (ks, kt), (vs, vt)))
        if h_o < 5e-2 and h_g < 5e-1 and math.isfinite(h_o + h_g):
            yaz(f"GDN: fla kullanılıyor (fla-torch fark: ileri {h_o:.1e}, geri {h_g:.1e})")
        else:
            os.environ["EKIN_TORCH_GDN"] = "1"
            yaz(f"GDN: fla sonucu tutmadı (ileri {h_o:.1e}, geri {h_g:.1e}) -> torch çekirdeği")
    except Exception as e:
        os.environ["EKIN_TORCH_GDN"] = "1"
        yaz(f"GDN: fla hata verdi ({e!r:.200}) -> torch çekirdeği")


# ----------------------------------------------------------------------------- bölücü yönlendirmesi (kök düzeltme)
def yonlendirme_kaybi(aux, y1, y2, keskin=5.0):
    """Bölücü olasılığını etiketlere hafifçe iter. Logit = keskin*(2p-1): karar eşiği p=0.5 ile aynı, gradyan sınırlı."""
    def bce(p, y):
        m = (y != 255).float()
        l = F.binary_cross_entropy_with_logits(keskin * (2 * p.float() - 1), (y == 1).float(), reduction="none")
        return (l * m).sum() / m.sum().clamp(min=1)
    k1 = bce(aux[0][1]["p"], y1)
    i2 = aux[1][1]
    y2p = torch.gather(y2, 1, aux[0][1]["sira"])                    # aşama-1 parçalarının başladığı baytlardaki etiket
    y2p = torch.where(i2["gecerli"], y2p, torch.full_like(y2p, 255))
    return k1, bce(i2["p"], y2p)


def kok_olcum(model, dog, et, n_belge=80, max_bayt=2500):
    """Sözlükteki kelimelerde: kök ana ağda (aşama-2) bölünmemiş %, aşama-1 ek sınırı F1. Saklı = eğitimde etiketi hiç verilmeyen kelimeler."""
    c = {False: [0] * 5, True: [0] * 5}
    for b in [d for d in bytes(dog[:4_000_000]).split(b"\x00") if len(d) > 300][:n_belge]:
        b = b[:max_bayt].decode("utf-8", "ignore").encode("utf-8")
        b0, b1 = sinirlar(model, b)
        pos = torch.nonzero(b0).flatten().tolist()
        ust = {pos[j] for j, s in enumerate(b1[:len(pos)].tolist()) if s}; alt = set(pos)
        for m in KELIME.finditer(b):
            a, s = m.span(); r = et.bak(m.group())
            if r is None or len(m.group()) < 4:
                continue
            t = c[r[2]]; ic = {p - a for p in range(a + 1, s) if p in alt}
            t[0] += 1; t[1] += not any(p in ust for p in range(a + 1, a + r[1]))
            t[2] += len(ic & set(r[0])); t[3] += len(ic); t[4] += len(r[0])
    return {("sakli" if h else "bilinen"): (round(100 * t[1] / max(t[0], 1), 1), round(2 * t[2] / max(t[3] + t[4], 1), 3)) for h, t in c.items()}


# ----------------------------------------------------------------------------- checkpoint
def ckpt_yukle(kosu):
    for ad in ("son.pt", "onceki.pt"):
        p = os.path.join(kosu, ad)
        if os.path.exists(p):
            try:
                return torch.load(p, map_location="cpu", weights_only=False), ad
            except Exception as e:
                print(f"   {ad} okunamadı: {e!r}", flush=True)
    return None, None


def ckpt_kaydet(kosu, model, opts, d):
    os.makedirs(YEREL, exist_ok=True)
    tmp = os.path.join(YEREL, "_ckpt.pt")
    torch.save({"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "d": d,
                "rng": {"np": np.random.get_state(), "py": random.getstate(),
                        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if CUDA else None}}, tmp)
    son, onceki = os.path.join(kosu, "son.pt"), os.path.join(kosu, "onceki.pt")
    shutil.copyfile(tmp, son + ".tmp")
    if os.path.exists(son):
        os.replace(son, onceki)
    os.replace(son + ".tmp", son)


# ----------------------------------------------------------------------------- ana döngü
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kosu", required=True)
    ap.add_argument("--veri", required=True)
    ap.add_argument("--saat", type=float, default=8)
    ap.add_argument("--ayar", default="otomatik")         # a100 | h100 | demo | otomatik
    ap.add_argument("--B", type=int, default=0)           # etkin batch (dizi); 0 = otomatik
    ap.add_argument("--L", type=int, default=4096)        # bayt bağlam
    ap.add_argument("--lr_muon", type=float, default=0.02)
    ap.add_argument("--lr_adam", type=float, default=2e-3)
    ap.add_argument("--alfa", type=float, default=0.03)
    ap.add_argument("--mtp_w", type=float, default=0.3)
    ap.add_argument("--isinma_adim", type=int, default=400)
    ap.add_argument("--log_adim", type=int, default=50)
    ap.add_argument("--deger_bayt", type=int, default=1_500_000)
    ap.add_argument("--kayit_dk", type=float, default=20)
    ap.add_argument("--deger_dk", type=float, default=30)
    ap.add_argument("--min_veri_gb", type=float, default=2.0)
    ap.add_argument("--ilk", default="")                  # ince ayar: başlangıç ağırlıkları (ekin_model.pt)
    ap.add_argument("--sozluk", default="")               # ek_sozluk.tsv: verilirse bölücü yönlendirmesi açık
    ap.add_argument("--w_yon", type=float, default=0.3)
    ap.add_argument("--N1", type=float, default=0)
    ap.add_argument("--N2", type=float, default=0)
    ap.add_argument("--mikro", type=int, default=0)
    ap.add_argument("--max_adim", type=int, default=0)    # yalnız test
    a = ap.parse_args()
    os.makedirs(a.kosu, exist_ok=True)
    log = open(os.path.join(a.kosu, "log.txt"), "a", encoding="utf-8")

    def yaz(*s):
        m = f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in s)
        print(m, flush=True); log.write(m + "\n"); log.flush()

    if os.path.exists(os.path.join(a.kosu, "BITTI")):
        yaz("BITTI dosyası var, eğitim zaten tamamlanmış."); return 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu = torch.cuda.get_device_name(0) if CUDA else "cpu"
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if CUDA else 0
    yaz(f"=== oturum basladi | GPU: {gpu} ({vram:.0f} GB)")
    if DEV == "xpu":
        torch.xpu.set_per_process_memory_fraction(float(os.environ.get("EKIN_VRAM_ORAN", "0.8")))
        os.environ["EKIN_TORCH_GDN"] = "1"
    gdn_sec(yaz)
    et = None
    if a.sozluk:
        et = Etiketleyici(a.sozluk); ekin_model.EMA_UST = 1 - 1e-3
        yaz(f"bölücü yönlendirmesi açık: {len(et.s)} kelime, {len(et.sakli)} saklı | ağırlık {a.w_yon}")

    # --- veri bekle
    veri = ParcaVeri(a.veri, a.L)
    while True:
        toplam = veri.tazele()
        mf = os.path.join(a.veri, "manifest.json")
        hazir = os.path.exists(mf) and json.load(open(mf)).get("hazir", False)
        if (toplam >= a.min_veri_gb * 1e9 or hazir) and toplam > 0:
            break
        yaz(f"veri bekleniyor: {toplam/1e9:.2f} GB hazır (en az {a.min_veri_gb} GB)"); time.sleep(120)
    dog = np.fromfile(os.path.join(a.veri, "dogrulama.bin"), dtype=np.uint8)
    yaz(f"veri: {toplam/1e9:.2f} GB, {len(veri.parcalar)} parça | doğrulama {len(dog)/1e6:.1f} MB")

    # --- model + durum
    ck, ck_ad = ckpt_yukle(a.kosu)
    if ck:
        d = ck["d"]
        yaz(f"DEVAM: {ck_ad} | adım {d['adim']} | {d['gecen']/3600:.2f}/{d['butce']/3600:.1f} saat | "
            f"{d['bayt']/1e9:.2f} GB görüldü | lr ölçek {d['lr_olcek']}")
    else:
        ayar = a.ayar
        if ayar == "otomatik":
            ayar = "h100" if ("H100" in gpu or "H200" in gpu) else ("a100" if vram >= 39 else "demo")
        B = a.B or {"a100": 64, "h100": 64, "demo": 32, "mini": 2}[ayar]
        mikro = {"a100": 32, "h100": 32, "demo": 16, "mini": 2}[ayar]
        d = dict(ayar_ad=ayar, ayar=AYARLAR[ayar], adim=0, gecen=0.0, butce=a.saat * 3600, bayt=0,
                 B=B, mikro=min(mikro, B), ckpt=True, lr_olcek=1.0, L=a.L, oturum=0, gecmis=[])
        if a.mikro:
            d["mikro"] = min(a.mikro, B)
        if a.ilk:
            ilk = torch.load(a.ilk, map_location="cpu", weights_only=False)
            d["ayar"] = dict(ilk["ayar"])
            if a.N1 and a.N2:
                d["ayar"]["hedef_N"] = (a.N1, a.N2)
        yaz(f"YENİ KOŞU: ayar {ayar} | etkin batch {B} x {a.L} bayt (mikro {d['mikro']}, ckpt açık) | bütçe {a.saat} saat")
    d["oturum"] += 1
    model = EkinH(EkinAyar(**d["ayar"])).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    opts = optimizerler(model, a.lr_muon, a.lr_adam)
    if ck:
        model.load_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            o.load_state_dict(s)
        r = ck["rng"]
        np.random.set_state(r["np"]); random.setstate(r["py"])
        torch.set_rng_state(r["torch"])
        if CUDA and r["cuda"] is not None:
            torch.cuda.set_rng_state(r["cuda"])
        del ck
    else:
        torch.manual_seed(0); np.random.seed(0); random.seed(0)
        if a.ilk:
            model.load_state_dict(ilk["model"]); del ilk
            yaz(f"İNCE AYAR: {a.ilk} ağırlıklarından başlanıyor")
    yaz(f"model: {n_par/1e6:.1f}M parametre | ayar {d['ayar_ad']} {d['ayar']}")
    CKPT["acik"] = d["ckpt"]
    if os.environ.get("EKIN_DERLE", "1") == "1":
        if CUDA:
            derleme_kur_cuda(model, yaz)
        else:
            derleme_kur(model)

    def ckpt_al(neden):
        t = time.time()
        ckpt_kaydet(a.kosu, model, opts, d)
        yaz(f"   checkpoint kaydedildi ({neden}, {time.time()-t:.0f} sn) | adım {d['adim']} | {d['gecen']/3600:.2f} saat")

    def geri_don():
        ck2, ad2 = ckpt_yukle(a.kosu)
        if ck2 is None:
            return False
        model.load_state_dict(ck2["model"])
        for o, s in zip(opts, ck2["opts"]):
            o.load_state_dict(s)
        olcek = d["lr_olcek"] / 2
        d.clear(); d.update(ck2["d"]); d["lr_olcek"] = olcek
        CKPT["acik"] = d["ckpt"]
        yaz(f"!! {ad2} checkpoint'ine dönüldü, öğrenme oranı ölçeği {olcek}")
        return True

    def degerlendirme(son=False):
        derleme(model, False)
        try:
            bpb = degerlendir(model, dog, L=min(a.L, 4096), max_bayt=a.deger_bayt * (2 if son else 1))
            p1, p2 = parca_istatistik(model, dog)
            yaz(f"** DOGRULAMA BPB: {bpb:.4f} | kelime başına parça: aşama-1 {p1:.2f}, aşama-2 {p2:.2f} (Bilge: 1.53 token)")
            kok = kok_olcum(model, dog, et) if et else None
            if kok:
                yaz(f"** KÖK BÜTÜN: bilinen %{kok['bilinen'][0]} | saklı %{kok['sakli'][0]}  ||  EK SINIRI F1: bilinen {kok['bilinen'][1]} | saklı {kok['sakli'][1]}")
            for s in BOLUTLE:
                yaz("   bölüt:", bolutle(model, s))
            for o in (ONEKLER if son else ONEKLER[:2] if d["adim"] else []):
                yaz("   üret:", repr(uret(model, o, n=300 if son else 150)))
            d["gecmis"].append({"adim": d["adim"], "saat": round(d["gecen"] / 3600, 3), "bpb": round(bpb, 4),
                                "parca1": round(p1, 3), "parca2": round(p2, 3), "gb": round(d["bayt"] / 1e9, 3), "kok": kok})
            return bpb
        finally:
            derleme(model, True)
            model.train()

    if a.ilk and d["adim"] == 0:
        yaz("--- ince ayardan ÖNCE:"); degerlendirme()
    son_kayit = time.time(); son_deger = time.time(); son_log = time.time(); bayt_log = 0
    oturum_adim = 0; ardisik_nan = 0
    while d["gecen"] < d["butce"] and not (a.max_adim and d["adim"] >= a.max_adim):
        oran = d["gecen"] / d["butce"]
        lm = min(lr_carpani(oran), (d["adim"] + 1) / a.isinma_adim) * d["lr_olcek"]
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lm
        t_adim = time.time()
        try:
            n_mikro = d["B"] // d["mikro"]
            ce_top = 0.0
            for _ in range(n_mikro):
                x = veri.yigin(d["mikro"])
                with torch.autocast(DEV, dtype=torch.bfloat16):
                    logit, logit2, aux = model(x[:, :-2])
                    ce = F.cross_entropy(logit.float().reshape(-1, 256), x[:, 1:-1].reshape(-1))
                    kayip = ce
                    if logit2 is not None:
                        kayip = kayip + a.mtp_w * F.cross_entropy(logit2.float().reshape(-1, 256), x[:, 2:].reshape(-1))
                    for (r, _) in aux:
                        kayip = kayip + a.alfa * r
                    if et is not None:
                        y1, y2 = et.yigin(x[:, :-2].cpu().numpy().astype(np.uint8))
                        k1, k2 = yonlendirme_kaybi(aux, torch.from_numpy(y1).to(DEV), torch.from_numpy(y2).to(DEV))
                        w = a.w_yon * min(1.0, (d["adim"] + 1) / a.isinma_adim)   # ısınmayla birlikte aç
                        kayip = kayip + w * (k1 + k2)
                (kayip / n_mikro).backward()
                ce_top += ce.item() / n_mikro
        except (torch.OutOfMemoryError, RuntimeError) as hata:
            if not isinstance(hata, torch.OutOfMemoryError) and "out of memory" not in str(hata).lower():
                raise
            for o in opts:
                o.zero_grad(set_to_none=True)
            x = logit = logit2 = aux = kayip = ce = None
            if CUDA:
                torch.cuda.empty_cache()
            if not d["ckpt"]:
                d["ckpt"] = True; CKPT["acik"] = True
                yaz("!! bellek yetmedi -> aktivasyon checkpoint açıldı")
            elif d["mikro"] > 1:
                d["mikro"] //= 2
                yaz(f"!! bellek yetmedi -> mikro-batch {d['mikro']} (biriktirme {d['B'] // d['mikro']})")
            else:
                raise
            continue
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            for o in opts:
                o.zero_grad(set_to_none=True)
            ardisik_nan += 1
            yaz(f"!! adım {d['adim']}: NaN/inf gradyan, atlandı ({ardisik_nan} art arda)")
            if ardisik_nan >= 10:
                if d["lr_olcek"] < 1 / 16 or not geri_don():
                    yaz("!! NaN düzelmiyor, duruluyor"); return 3
                ardisik_nan = 0
            continue
        ardisik_nan = 0
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)
        if CUDA:
            torch.cuda.synchronize()
        d["adim"] += 1; oturum_adim += 1
        bayt = d["B"] * a.L
        d["bayt"] += bayt; bayt_log += bayt
        if oturum_adim > 3:            # derleme/ısınma adımları bütçeden sayılmaz
            d["gecen"] += time.time() - t_adim
        elif oturum_adim == 3:
            son_log = time.time(); bayt_log = 0
            yaz("   derleme/ısınma bitti, süre sayımı başladı")

        if d["adim"] % a.log_adim == 0 and oturum_adim > 3:
            dt = max(time.time() - son_log, 1e-3)
            oranlar = "/".join(f"{s['oran'].item():.2f}" for _, s in aux)
            yaz(f"adım {d['adim']} | {d['gecen']/3600:.2f}/{d['butce']/3600:.1f} sa | ce {ce_top:.4f} (bpb~{ce_top/math.log(2):.3f}) | "
                f"gn {gn.item():.2f} | lr× {lm:.2f} | {bayt_log/dt/1e3:.0f} K bayt/s | {d['bayt']/1e9:.2f} GB | "
                f"oran {oranlar} | {f'yön {k1.item():.3f}/{k2.item():.3f} | ' if et is not None else ''}bellek {(torch.cuda.max_memory_allocated() if CUDA else 0)/1e9:.1f} GB")
            son_log = time.time(); bayt_log = 0
        if time.time() - son_deger > a.deger_dk * 60:
            degerlendirme()
            yeni = veri.tazele()
            yaz(f"   veri: {yeni/1e9:.2f} GB, {len(veri.parcalar)} parça")
            son_deger = time.time(); son_log = time.time(); bayt_log = 0
        if time.time() - son_kayit > a.kayit_dk * 60:
            ckpt_al("periyodik")
            son_kayit = time.time(); son_log = time.time(); bayt_log = 0

    yaz(f"=== bütçe doldu: {d['adim']} adım, {d['gecen']/3600:.2f} saat, {d['bayt']/1e9:.2f} GB görüldü")
    bpb = degerlendirme(son=True)
    ckpt_al("son")
    torch.save({"model": model.state_dict(), "ayar": d["ayar"]}, os.path.join(YEREL, "_model.pt"))
    shutil.copyfile(os.path.join(YEREL, "_model.pt"), os.path.join(a.kosu, "ekin_model.pt"))
    json.dump({"bpb": bpb, "adim": d["adim"], "saat": d["gecen"] / 3600, "gb": d["bayt"] / 1e9,
               "param_M": n_par / 1e6, "gpu": gpu, "gecmis": d["gecmis"]},
              open(os.path.join(a.kosu, "sonuc.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(a.kosu, "BITTI"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    yaz("=== EĞİTİM TAMAMLANDI ===")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
