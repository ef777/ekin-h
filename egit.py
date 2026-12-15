"""Süre bütçeli eğitim: EKİN-H (bayt) veya kontrol Transformer (BPE).

  calistir.bat egit.py --model ekin --dakika 60
  calistir.bat egit.py --model kontrol --dakika 60
  calistir.bat egit.py --model ekin --ayar 2b --olcek 30      # 2B ölçek testi (30 adım)
"""
import os, sys, time, math, json, argparse, random
import numpy as np
os.environ.setdefault("EKIN_TORCH_GDN", "1")   # fla geri yönü A770 SLM sınırını aşıyor -> kendi paralel tarama çekirdeğimiz
import torch
import torch._dynamo
torch._dynamo.config.specialize_float = True    # A770: fp64 yok -> float sabitleri göm
torch._dynamo.config.cache_size_limit = 64
import torch.nn.functional as F

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOK)
from ekin.model import EkinH, EkinAyar, KontrolTransformer, KontrolAyar, Asama, CKPT, Blok, MHCAlt, SwiGLU


def derleme_kur(model):
    """Blok'lar + mHC içindeki SwiGLU'lar derlenir. MHCAlt'ın kendisi DERLENMEZ:
    A770'te derlenmiş mHC geri yönü NaN üretiyor (testler/teshis_nan.py, 2026-12-15)."""
    mhc_ici = {id(m.f) for m in model.modules() if isinstance(m, MHCAlt)}
    for m in model.modules():
        if isinstance(m, Blok):
            m._f_ham = m._f
            m._f_der = torch.compile(m._f, dynamic=True)
            m._f = m._f_der
        elif isinstance(m, MHCAlt) and os.environ.get("EKIN_MHC_DERLE") == "1":   # hız denemesi (NaN riski)
            m._f_ham = m._f
            m._f_der = torch.compile(m._f, dynamic=True)
            m._f = m._f_der
        elif isinstance(m, SwiGLU) and id(m) in mhc_ici and os.environ.get("EKIN_MHC_DERLE") != "1":
            m._fw_ham = m.forward
            m._fw_der = torch.compile(m.forward, dynamic=True)
            m.forward = m._fw_der


def derleme(model, acik):
    for m in model.modules():
        if hasattr(m, "_f_der"):
            m._f = m._f_der if acik else m._f_ham
        if hasattr(m, "_fw_der"):
            m.forward = m._fw_der if acik else m._fw_ham

VERI = os.path.join(KOK, "veri")
DEV = "xpu"
# Windows: VRAM dolunca sürücü sessizce sistem RAM'ine taşıyor (paylaşımlı bellek) -> yavaşlama/DEVICE_LOST.
# Sınır koy: aşılırsa normal OOM hatası verilsin.
torch.xpu.set_per_process_memory_fraction(float(os.environ.get("EKIN_VRAM_ORAN", "0.8")))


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


def optimizerler(model, lr_muon, lr_adam, wd=0.0):
    def carpan(ad):
        if ad.startswith("govde.ic.ic."):
            return 1.0          # ana ağ
        if ad.startswith("govde.ic."):
            return 1.5          # aşama-1
        if ad.startswith("govde.") or ad.startswith("mtp"):
            return 2.0          # bayt aşaması
        return 1.0
    adam_haric = ("gom", "bas.", "yon.", "din", "art.")
    gruplar_m, gruplar_a = {}, {}
    for ad, p in model.named_parameters():
        if not p.requires_grad:
            continue
        c = carpan(ad)
        muon_mu = p.ndim == 2 and not any(h in ad for h in adam_haric)
        hedef = gruplar_m if muon_mu else gruplar_a
        hedef.setdefault(c, []).append(p)
    om = Muon([{"params": ps, "lr": lr_muon * c, "lr0": lr_muon * c} for c, ps in gruplar_m.items()], wd=wd)
    oa = torch.optim.AdamW([{"params": ps, "lr": lr_adam * c, "lr0": lr_adam * c} for c, ps in gruplar_a.items()],
                           betas=(0.9, 0.95), weight_decay=0.0, eps=1e-10)
    return [om, oa]


def lr_carpani(oran, isinma=0.03, sonum=0.25):
    if oran < isinma:
        return oran / isinma
    if oran > 1 - sonum:
        return max(0.0, (1 - oran) / sonum)
    return 1.0


# ----------------------------------------------------------------------------- veri
class BaytVeri:
    def __init__(self, yol, L):
        self.v = np.memmap(yol, dtype=np.uint8, mode="r")
        self.L = L

    def yigin(self, B):
        ix = np.random.randint(0, len(self.v) - self.L - 3, B)
        x = np.stack([self.v[i:i + self.L + 2] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(DEV, non_blocking=True)


class TokenVeri:
    def __init__(self, yol, L):
        self.v = np.memmap(yol, dtype=np.uint16, mode="r")
        self.L = L

    def yigin(self, B):
        ix = np.random.randint(0, len(self.v) - self.L - 2, B)
        x = np.stack([self.v[i:i + self.L + 1] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(DEV, non_blocking=True)


# ----------------------------------------------------------------------------- değerlendirme
@torch.no_grad()
def degerlendir_ekin(model, L, max_bayt=1_000_000, B=8):
    v = np.fromfile(os.path.join(VERI, "dogrulama.bin"), dtype=np.uint8)[:max_bayt]
    n = (len(v) - 1) // L
    nats, sayi = 0.0, 0
    model.eval()
    for s in range(0, n, B):
        idx = list(range(s, min(n, s + B)))
        x = torch.from_numpy(np.stack([v[i * L:i * L + L + 1] for i in idx]).astype(np.int64)).to(DEV)
        with torch.autocast("xpu", dtype=torch.bfloat16):
            logit, _, _ = model(x[:, :-1])
        nats += F.cross_entropy(logit.float().reshape(-1, 256), x[:, 1:].reshape(-1), reduction="sum").item()
        sayi += x[:, 1:].numel()
    model.train()
    return nats / sayi / math.log(2)


@torch.no_grad()
def degerlendir_kontrol(model, tok, T, max_bayt=1_000_000, B=8):
    v = np.fromfile(os.path.join(VERI, "dogrulama.bin"), dtype=np.uint8)[:max_bayt]
    belgeler = [d.decode("utf-8", "ignore") for d in v.tobytes().split(b"\x00") if d]
    ayr = tok.token_to_id("<|ayr|>")
    ids = []
    for e in tok.encode_batch(belgeler):
        ids += e.ids + [ayr]
    bayt = sum(len(d.encode("utf-8")) + 1 for d in belgeler)
    ids = torch.tensor(ids, dtype=torch.long)
    n = (len(ids) - 1) // T
    nats, tok_sayi = 0.0, 0
    model.eval()
    for s in range(0, n, B):
        idx = list(range(s, min(n, s + B)))
        x = torch.stack([ids[i * T:i * T + T + 1] for i in idx]).to(DEV)
        with torch.autocast("xpu", dtype=torch.bfloat16):
            logit, _, _ = model(x[:, :-1])
        nats += F.cross_entropy(logit.float().reshape(-1, logit.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
        tok_sayi += x[:, 1:].numel()
    model.train()
    kapsanan_bayt = bayt * tok_sayi / len(ids)
    return nats / kapsanan_bayt / math.log(2)


# ----------------------------------------------------------------------------- bölütleme görselleştirme
@torch.no_grad()
def bolutle(model, metin):
    b = metin.encode("utf-8")
    x = torch.tensor([list(b)], device=DEV)
    kayit = []
    hooks = []
    for m in model.modules():
        if isinstance(m, Asama):
            hooks.append(m.yon.register_forward_hook(lambda mod, i, o: kayit.append(o[1][0].cpu())))
    model.eval()
    with torch.autocast("xpu", dtype=torch.bfloat16):
        model(x)
    model.train()
    for h in hooks:
        h.remove()
    b0 = kayit[0]                                    # bayt sınırları
    b1 = kayit[1] if len(kayit) > 1 else None        # parça sınırları (aşama-1)
    pos0 = torch.nonzero(b0).flatten().tolist()
    kelime_sinir = set()
    if b1 is not None:
        for j, s in enumerate(b1[:len(pos0)].tolist()):
            if s:
                kelime_sinir.add(pos0[j])
    cikti = bytearray()
    for i, by in enumerate(b):
        if i in kelime_sinir and i > 0:
            cikti += " ‖ ".encode()
        elif b0[i] and i > 0:
            cikti += b"|"
        cikti.append(by)
    return cikti.decode("utf-8", "replace")


@torch.no_grad()
def uret_ekin(model, onek, n=300, sicaklik=0.8, L=2048):
    x = list(onek.encode("utf-8"))
    model.eval()
    for _ in range(n):
        t = torch.tensor([x[-L:]], device=DEV)
        with torch.autocast("xpu", dtype=torch.bfloat16):
            logit, _, _ = model(t)
        p = F.softmax(logit[0, -1].float() / sicaklik, -1)
        nx = torch.multinomial(p, 1).item()
        if nx == 0:
            break
        x.append(nx)
    model.train()
    return bytes(x).decode("utf-8", "replace")


@torch.no_grad()
def uret_kontrol(model, tok, onek, n=100, sicaklik=0.8):
    x = tok.encode(onek).ids
    ayr = tok.token_to_id("<|ayr|>")
    model.eval()
    for _ in range(n):
        t = torch.tensor([x[-1024:]], device=DEV)
        with torch.autocast("xpu", dtype=torch.bfloat16):
            logit, _, _ = model(t)
        nx = torch.multinomial(F.softmax(logit[0, -1].float() / sicaklik, -1), 1).item()
        if nx == ayr:
            break
        x.append(nx)
    model.train()
    return tok.decode(x)


ONEKLER = ["Türkiye Cumhuriyeti'nin başkenti", "Arkadaşlar merhaba, bilgisayarım dün akşamdan beri",
           "Osmanlı İmparatorluğu'nun kuruluşu", "Evlerimizden çıkıp"]
BOLUTLE = ["Evlerimizden çıkıp İstanbul'daki arkadaşlarımızla buluştuk.",
           "Çekoslovakyalılaştıramadıklarımızdanmışsınız.",
           "Bilgisayarım açılmıyor, ekran kartını değiştirmem gerekiyor mu?"]


# ----------------------------------------------------------------------------- ana döngü
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ekin", "kontrol"], default="ekin")
    ap.add_argument("--dakika", type=float, default=60)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--L", type=int, default=4096)       # ekin: bayt; kontrol: token (aşağıda)
    ap.add_argument("--T", type=int, default=1024)       # kontrol token uzunluğu
    ap.add_argument("--lr_muon", type=float, default=0.02)
    ap.add_argument("--lr_adam", type=float, default=3e-3)
    ap.add_argument("--alfa", type=float, default=0.03)
    ap.add_argument("--mtp_w", type=float, default=0.3)
    ap.add_argument("--ayar", default="demo")
    ap.add_argument("--olcek", type=int, default=0)      # >0: sadece N adım hız/bellek testi
    ap.add_argument("--kayit_aralik", type=int, default=25)
    ap.add_argument("--deger_dk", type=float, default=10)
    ap.add_argument("--ad", default=None)
    ap.add_argument("--derle", action="store_true")
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--isinma_adim", type=int, default=300)
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    CKPT["acik"] = a.ckpt

    ad = a.ad or f"{a.model}_{a.ayar}_{time.strftime('%m%d_%H%M')}"
    kdir = os.path.join(KOK, "kosular", ad); os.makedirs(kdir, exist_ok=True)
    log = open(os.path.join(kdir, "log.txt"), "a", encoding="utf-8")

    def yaz(*s):
        m = " ".join(str(x) for x in s)
        print(m, flush=True); log.write(m + "\n"); log.flush()

    tok = None
    if a.model == "ekin":
        if a.ayar == "2b":
            ay = EkinAyar(d=(768, 1536, 2560), n_bas=(6, 12, 20), n_kod=(2, 2), n_coz=(2, 2), ana_katman=24)
        else:
            ay = EkinAyar()
        model = EkinH(ay)
        veri = BaytVeri(os.path.join(VERI, "egitim.bin"), a.L)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(VERI, "bpe32k.json"))
        ay = KontrolAyar(sozluk=tok.get_vocab_size())
        model = KontrolTransformer(ay)
        veri = TokenVeri(os.path.join(VERI, "egitim_bpe.bin"), a.T)
    model = model.to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    yaz(f"== {ad} | parametre: {n_par/1e6:.1f}M | ayar: {ay}")
    yaz(f"   args: {vars(a)}")
    if a.derle:
        derleme_kur(model)
    ileri = model
    opts = optimizerler(model, a.lr_muon, a.lr_adam)

    butce = a.dakika * 60
    t0 = time.time(); son_deger = t0; adim = 0; bayt_top = 0; nan_say = 0; ardisik = 0
    son_k = time.time(); bayt_k = 0
    while True:
        gecen = time.time() - t0
        if (a.olcek and adim >= a.olcek) or (not a.olcek and gecen >= butce):
            break
        oran = min(1.0, gecen / butce)
        lm = min(lr_carpani(oran), (adim + 1) / a.isinma_adim)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lm
        x = veri.yigin(a.B)
        with torch.autocast("xpu", dtype=torch.bfloat16):
            if a.model == "ekin":
                logit, logit2, aux = ileri(x[:, :-2])
                ce = F.cross_entropy(logit.float().reshape(-1, 256), x[:, 1:-1].reshape(-1))
                kayip = ce
                if logit2 is not None:
                    ce2 = F.cross_entropy(logit2.float().reshape(-1, 256), x[:, 2:].reshape(-1))
                    kayip = kayip + a.mtp_w * ce2
                for (r, _) in aux:
                    kayip = kayip + a.alfa * r
                bayt_adim = x[:, :-2].numel()
            else:
                logit, _, _ = ileri(x[:, :-1])
                ce = F.cross_entropy(logit.float().reshape(-1, logit.shape[-1]), x[:, 1:].reshape(-1))
                kayip = ce
                bayt_adim = x[:, :-1].numel() * 4.5   # yaklaşık (log için); gerçek BPB değerlendirmede
        kayip.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            nan_say += 1; ardisik += 1
            yaz(f"!! adim {adim}: gradyan NaN/inf, adim atlandi (toplam {nan_say})")
            for o in opts:
                o.zero_grad(set_to_none=True)
            if ardisik > 10:
                yaz("!! cok fazla NaN, durduruluyor"); break
            continue
        ardisik = 0
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)
        adim += 1; bayt_top += bayt_adim; bayt_k += bayt_adim
        if adim == 3:   # ilk adımlar derleme: bütçeyi buradan başlat
            yaz(f"   derleme/isinma bitti ({(time.time()-t0)/60:.1f} dk), sure butcesi simdi basliyor")
            t0 = time.time(); son_deger = t0; son_k = t0; bayt_k = 0
        if adim % a.kayit_aralik == 0 or adim <= 3 or a.olcek:
            torch.xpu.synchronize()
            dt = max(time.time() - son_k, 1e-3)
            ek = ""
            if a.model == "ekin":
                ek = " oran: " + "/".join(f"{s['oran'].item():.2f}" for _, s in aux) + f" bpb~{ce.item()/math.log(2):.3f}"
            mem = torch.xpu.max_memory_allocated() / 1e9
            yaz(f"adim {adim} | t {gecen/60:5.1f}dk | ce {ce.item():.4f} | gn {gn.item():.2f} | lr× {lm:.2f} |"
                f" {bayt_k/dt/1e3:.1f} K bayt/s | bellek {mem:.1f}GB |{ek}")
            son_k = time.time(); bayt_k = 0
        if not a.olcek and time.time() - son_deger > a.deger_dk * 60:
            son_deger = time.time()
            ara_degerlendir(a, model, tok, yaz)

    toplam = time.time() - t0
    yaz(f"== bitti: {adim} adım, {toplam/60:.1f} dk, ~{bayt_top/1e6:.0f} MB görüldü")
    if a.olcek:
        return
    bpb = ara_degerlendir(a, model, tok, yaz, son=True)
    torch.save({"model": model.state_dict(), "ayar": ay.__dict__, "args": vars(a), "bpb": bpb}, os.path.join(kdir, "son.pt"))
    json.dump({"bpb": bpb, "adim": adim, "dakika": toplam / 60, "param_M": n_par / 1e6}, open(os.path.join(kdir, "sonuc.json"), "w"))


def ara_degerlendir(a, model, tok, yaz, son=False):
    derleme(model, False)
    try:
        return _ara_degerlendir(a, model, tok, yaz, son)
    finally:
        derleme(model, a.derle)


def _ara_degerlendir(a, model, tok, yaz, son=False):
    if a.model == "ekin":
        bpb = degerlendir_ekin(model, 2048, max_bayt=2_000_000 if son else 500_000)
        yaz(f"** DOGRULAMA BPB: {bpb:.4f}")
        for s in BOLUTLE:
            yaz("   bölüt:", bolutle(model, s))
        for o in (ONEKLER if son else ONEKLER[:2]):
            yaz("   üret:", repr(uret_ekin(model, o, n=250 if son else 120)))
    else:
        bpb = degerlendir_kontrol(model, tok, a.T, max_bayt=2_000_000 if son else 500_000)
        yaz(f"** DOGRULAMA BPB: {bpb:.4f}")
        for o in (ONEKLER if son else ONEKLER[:2]):
            yaz("   üret:", repr(uret_kontrol(model, tok, o, n=80 if son else 40)))
    return bpb


if __name__ == "__main__":
    main()
