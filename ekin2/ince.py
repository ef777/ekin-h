"""İnce ayar: UD eğitim bölümündeki insan etiketleriyle kök sonu seçimi. Kelime başına softmax: kök ya kelimenin sonunda ya da i. harften önce biter.
Yardımcı görev: Zemberek'in seçtiği çözümün ek sınırları (tüm sınırlar; insan etiketi değil, öğretmen). Ayar yalnız dev ile; test hiç okunmaz.
Derlem etiketi: derlemler kök anlayışında ayrıştığı için eğitimde cümlenin başına derlem simgesi konur (%30 olasılıkla 'bilinmiyor'). Asıl sonuç 'bilinmiyor' ile verilir."""
import os, sys, time, argparse, pickle
K = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [K, os.path.dirname(K)]
import numpy as np, torch, torch.nn.functional as F
import model as M
from veri import *; from olcu import *
DERLEM = ["?", "boun", "kenet", "imst", "penn", "tourism", "atis", "framenet"]; ONEK = 2                         # [derlem][boşluk]
ASC = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU"); KLAV = "abcçdefgğhıijklmnoöprsştuüvyz"
BUY = lambda s: s.replace("i", "İ").replace("ı", "I").upper()


def boz(c, r, kip):
    """-> (metin, [(bas, son, kok_konumu)]) ; harf ekleme/silmede sınır birlikte kayar."""
    h, kes = list(c.metin), []
    W = [(k.bas, k.bas + len(k.metin), k.bas + k.kok) for k in c.kelimeler]
    if kip == "temiz": return c.metin, W
    if kip == "ascii": return c.metin.translate(ASC), W
    if kip == "buyuk": t = BUY(c.metin); return (t, W) if len(t) == len(c.metin) else (c.metin, W)
    if kip == "kucuk": t = kucuk(c.metin); return (t, W) if len(t) == len(c.metin) else (c.metin, W)
    cikti, YW, son = [], [], 0
    for a, b, k in W:
        cikti.append("".join(h[son:a])); n0 = sum(map(len, cikti)); w = h[a:b]; kk = k - a
        if len(w) >= 4 and r.random() < (1.0 if kip == "hata1" else .5):
            i = int(r.integers(0, len(w))); t = 0 if kip == "hata1" else int(r.integers(0, 4)); x = KLAV[int(r.integers(0, len(KLAV)))]
            if t == 0: w[i] = x
            elif t == 1 and len(w) > 4: del w[i]; kk -= i < kk
            elif t == 2: w.insert(i, x); kk += i < kk
            elif t == 3 and i + 1 < len(w): w[i], w[i + 1] = w[i + 1], w[i]
        cikti.append("".join(w)); YW.append((n0, n0 + len(w), n0 + max(1, min(kk, len(w))))); son = b
    cikti.append("".join(h[son:])); return "".join(cikti), YW


def paketle(O, ekler, derlemler, L0=0):
    """O: [(metin, W)] -> tensörler. Kelime başına aday: konumlar a+1..b (b = bölme)"""
    L = (max(len(t) for t, _ in O) + ONEK + 1 + 15) // 16 * 16; X = np.zeros((len(O), L), np.int64); D = np.array(derlemler); G = np.full((len(O), L + 1), -1); H = np.zeros((len(O), L), np.float32); E = np.full((len(O), L), -1.0, np.float32); w = 0
    for i, (t, W) in enumerate(O):
        X[i, 1] = M.SOZLUK[" "]; X[i, 0] = M.BILINMEYEN; X[i, ONEK:ONEK + len(t)] = M.kodla(t); X[i, ONEK + len(t)] = M.SOZLUK["\n"]
        for j, (a, b, k) in enumerate(W):
            G[i, ONEK + a + 1:ONEK + b + 1] = w; H[i, ONEK + k] = 1; w += 1
            if ekler and ekler[i][j] is not None:
                E[i, ONEK + a + 1:ONEK + b] = 0
                for u in ekler[i][j]: E[i, ONEK + a + u] = 1
    return X, D, G[:, :L], H, E, w


class Bolucu2(torch.nn.Module):
    def __init__(s, d, n, birak): super().__init__(); s.g = M.Ekin2(d, n, d // 64, birak); s.derlem = torch.nn.Embedding(len(DERLEM), d); torch.nn.init.zeros_(s.derlem.weight); s.son = torch.nn.Parameter(torch.zeros(1))
    def forward(s, X, D):
        g = s.g; L = X.shape[1]; hd = g.ayar["d"] // g.ayar["h"]; f = torch.outer(torch.arange(L, device=X.device).float(), 10000.0 ** (-torch.arange(0, hd, 2, device=X.device).float() / hd)); cs = f.cos(), f.sin()
        h = g.gom(X) + s.derlem(D)[:, None]; m = (X == M.DOLGU)[:, None, None, :]
        for b in g.blok: h = b(h, cs, m)
        return g.sinir(g.son(h))


def kelime_kaybi(p, MK, H, w):
    """MK: [cümle, kelime, konum] maske. Dizinleme yok: A770 sürücüsü scatter'da çöküyor."""
    lp = p[:, None, :].expand(-1, MK.shape[1], -1).masked_fill(MK < .5, -1e4).log_softmax(-1); return -(lp * MK * H[:, None, :]).sum() / w


def maske(G):
    """kelime numaralarını cümle içi sıraya çevirip maske kurar (CPU)"""
    ilk = np.where(G >= 0, G, 1 << 30).min(1, keepdims=True); S = np.where(G >= 0, G - ilk, -1); n = (S.max() + 8) // 8 * 8; return (S[:, None, :] == np.arange(n)[None, :, None]).astype(np.float32)


@torch.no_grad()
def puanla(m, C, kip, derlem="?", dev="xpu", tohum=0, parti=48, ham=False):
    """-> her cümle için her kelimede konum puanları (log olasılık) ve bozulmuş kelime+altın"""
    r = np.random.default_rng(tohum); O = [boz(c, r, kip) for c in C]; S = sorted(range(len(O)), key=lambda i: len(O[i][0])); R = [None] * len(O); m.eval()
    for q in range(0, len(S), parti):
        I = S[q:q + parti]; X, D, G, H, E, w = paketle([O[i] for i in I], None, [DERLEM.index(derlem if derlem != "*" else C[i].derlem if C[i].derlem in DERLEM else "?") for i in I])
        with torch.autocast(dev, dtype=torch.bfloat16): p, _ = m(torch.from_numpy(X).to(dev), torch.from_numpy(D).to(dev))
        p = p.float().cpu().numpy()
        for j, i in enumerate(I):
            R[i] = []
            for a, b, k in O[i][1]: v = p[j, ONEK + a + 1:ONEK + b + 1]; v = v - v.max(); R[i].append((v - np.log(np.exp(v).sum()), O[i][0][a:b], k - a))
    m.train(); return R


def puan(C, R):
    """Ölçü özgün kelime uzunluğu/ekliliğine göre; tahmin bozulmuş kelimede, altın birlikte kayar."""
    n = d = e = ed = 0
    for c, x in zip(C, R):
        for k, (v, w, g) in zip(c.kelimeler, x):
            if len(k.metin) < 4: continue
            ok = int(v.argmax()) + 1 == g; n += 1; d += ok
            if k.kok < len(k.metin): e += 1; ed += ok
    return {"ekli": 100 * ed / e, "yalin": 100 * (d - ed) / (n - e), "tum": 100 * d / n, "n": n, "ekli_n": e}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--on", default="on.pt"); ap.add_argument("--ad", default="ince"); ap.add_argument("--tur", type=int, default=8); ap.add_argument("--karakter", type=int, default=9000); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--tohum", type=int, default=0); ap.add_argument("--birak", type=float, default=.1); ap.add_argument("--temiz", type=float, default=.45); ap.add_argument("--ek", type=float, default=.3); ap.add_argument("--sozde", default=""); a = ap.parse_args()
    torch.xpu.set_per_process_memory_fraction(.65); torch.manual_seed(a.tohum); r = np.random.default_rng(a.tohum); os.chdir(K); B = bolum(); ZB = pickle.load(open("zemberek.pkl", "rb"))
    c0 = torch.load(a.on, map_location="cpu", weights_only=False); m = Bolucu2(c0["ayar"]["d"], c0["ayar"]["n"], a.birak); (m if any(k.startswith("g.") for k in c0["model"]) else m.g).load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c0["model"].items()}); m.to("xpu")
    EK = []
    for c, x in zip(B["egitim"], ZB["egitim"]):
        y = []
        for j, k in enumerate(c.kelimeler):
            z = x[j] if isinstance(x, list) else None
            if not z or z[1] is None or z[0] != k.metin or sum(len(q[1]) for q in z[1]) != len(k.metin): y.append(None); continue
            u, s = 0, []
            for _, e, _ in z[1]:
                u += len(e)
                if e and u < len(k.metin): s.append(u)
            y.append(s)
        EK.append(y)
    C = B["egitim"]
    if a.sozde: S_ = [Cumle(t, [Kelime(*k) for k in K_], d) for t, K_, d in pickle.load(open(a.sozde, "rb"))]; C = S_ + C; EK = [[None] * len(c.kelimeler) for c in S_] + EK
    G1 = [p for n, p in m.named_parameters() if p.ndim >= 2]; G2 = [p for n, p in m.named_parameters() if p.ndim < 2]
    o = torch.optim.AdamW([{"params": G1, "weight_decay": .03}, {"params": G2, "weight_decay": 0.0}], lr=a.lr, betas=(.9, .98)); ema = {n: p.detach().clone() for n, p in m.state_dict().items()}; adim = bt = 0; iyi = (0, 0); YOL = a.ad + ".pt"
    if os.path.exists(YOL + ".devam"): q = torch.load(YOL + ".devam", map_location="cpu", weights_only=False); m.load_state_dict(q["m"]); o.load_state_dict(q["o"]); ema = {n: v.to("xpu") for n, v in q["ema"].items()}; adim, bt, iyi = q["adim"], q["tur"], q["iyi"]; print("devam: tur", bt, flush=True)
    uz = np.array([len(c.metin) for c in C]); t0 = time.time()
    def paketler():
        I = np.argsort(uz + r.normal(0, 4, len(uz)) + r.random(len(uz))); P, q, mx = [], [], 0
        for i in I:
            mx2 = max(mx, uz[i] + 18)
            if q and mx2 * (len(q) + 1) > a.karakter: P.append(q); q, mx2 = [], uz[i] + 18
            q.append(i); mx = mx2
        return P + [q]
    top = len(paketler()) * a.tur; print('adım/tur', top // a.tur, flush=True)
    for t in range(bt, a.tur):
        P = paketler(); r.shuffle(P); ort = []
        for q in P:
            kip = r.choice(["temiz", "ascii", "buyuk", "kucuk", "hata1", "hata"], p=[a.temiz] + [(1 - a.temiz) * z for z in (.3, .06, .09, .3, .25)], size=len(q)); O = [boz(C[i], r, k) for i, k in zip(q, kip)]
            ek = [EK[i] if k in ("temiz", "ascii", "buyuk", "kucuk") else [None] * len(C[i].kelimeler) for i, k in zip(q, kip)]; X, D, G, H, E, w = paketle(O, ek, [DERLEM.index(C[i].derlem) if r.random() > .3 else 0 for i in q]); X, D, G, H, E = (torch.from_numpy(v).to("xpu") for v in (X, D, maske(G), H, E))
            u = adim / top; lr = a.lr * min((adim + 1) / 300, 1) * max(.02, 1 - u)
            for g in o.param_groups: g["lr"] = lr
            with torch.autocast("xpu", dtype=torch.bfloat16): p, e = m(X, D)
            kk = kelime_kaybi(p, G, H, w); mm = (E >= 0).float(); ke = (F.binary_cross_entropy_with_logits(e, E.clamp(min=0), reduction="none") * mm).sum() / mm.sum().clamp(min=1); (kk + a.ek * ke).backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step(); o.zero_grad(set_to_none=True); adim += 1
            if adim % 4 == 0:
                with torch.no_grad():
                    for n, v in m.state_dict().items(): ema[n].lerp_(v.float(), .02)
            if adim % 50 == 0:
                ort.append(kk.item())
                if not np.isfinite(ort[-1]): print("!! NaN"); sys.exit(3)
            if adim % 500 == 0 or (a.sozde and adim % 4000 == 0): print(f"adım {adim}/{top} | {(time.time()-t0)/60:.1f} dk | kayıp {np.mean(ort[-10:]):.4f} | {torch.xpu.max_memory_allocated()/1e9:.1f} GB", flush=True)
        ham = {n: v.detach().clone() for n, v in m.state_dict().items()}; s = {}
        for ad, w_ in (("ham", ham), ("ema", ema)):
            m.load_state_dict(w_); s[ad] = puan(B["dev"], puanla(m, B["dev"], "temiz"))
        sec = max(s, key=lambda x: s[x]["tum"]); m.load_state_dict({"ham": ham, "ema": ema}[sec]); y = {k: puan(B["dev"], puanla(m, B["dev"], k))["ekli"] for k in ("ascii", "hata1")}
        print(f"== tur {t} ({(time.time()-t0)/60:.1f} dk) ham ekli {s['ham']['ekli']:.2f} tüm {s['ham']['tum']:.2f} | ema ekli {s['ema']['ekli']:.2f} tüm {s['ema']['tum']:.2f} | ascii {y['ascii']:.2f} hata {y['hata1']:.2f}", flush=True)
        if s[sec]["tum"] > iyi[0]: iyi = (s[sec]["tum"], t); torch.save({"model": {n: v.half() if v.is_floating_point() else v for n, v in m.state_dict().items()}, "ayar": c0["ayar"], "dev": s[sec]}, YOL)
        m.load_state_dict(ham); torch.save({"m": m.state_dict(), "o": o.state_dict(), "ema": ema, "adim": adim, "tur": t + 1, "iyi": iyi}, YOL + ".devam.tmp"); os.replace(YOL + ".devam.tmp", YOL + ".devam")
    os.remove(YOL + ".devam"); print("bitti, en iyi dev", iyi, flush=True)
