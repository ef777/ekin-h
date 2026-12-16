"""Ön eğitim: bozulmuş metinden özgün harfleri geri bulma (maskeli kelime/parça, Türkçe karaktersiz yazım, büyük harf, harf hatası). 5 dk'da bir checkpoint."""
import os, sys, time, math, threading, queue, argparse
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np, torch, torch.nn.functional as F
import importlib.util
spec = importlib.util.spec_from_file_location("ekin2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.py")); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
from egit import Muon
ap = argparse.ArgumentParser(); ap.add_argument("--dakika", type=float, default=90); ap.add_argument("--B", type=int, default=96); ap.add_argument("--L", type=int, default=320); ap.add_argument("--ad", default="on"); ap.add_argument("--lr", type=float, default=0.012); ap.add_argument("--d", type=int, default=384); ap.add_argument("--n", type=int, default=8); a = ap.parse_args()
torch.xpu.set_per_process_memory_fraction(0.65); torch.manual_seed(0); K = os.path.dirname(os.path.abspath(__file__)); YOL = os.path.join(K, a.ad + ".pt")
kod = np.full(0x3000, M.BILINMEYEN, np.int64)
for h, i in M.SOZLUK.items(): kod[ord(h)] = i
tab = lambda s, t: {M.SOZLUK[x]: M.SOZLUK[y] for x, y in zip(s, t)}
asc = np.arange(M.V); [asc.__setitem__(k, v) for k, v in tab("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU").items()]
KUC, BUY = "abcçdefgğhıijklmnoöprsştuüvyzqwx", "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX"; buy = np.arange(M.V); [buy.__setitem__(k, v) for k, v in tab(KUC, BUY).items()]; kuc = np.arange(M.V); [kuc.__setitem__(k, v) for k, v in tab(BUY, KUC).items()]
harfmi = np.zeros(M.V, bool); harfmi[[M.SOZLUK[h] for h in KUC + BUY]] = True; kucler = np.array([M.SOZLUK[h] for h in KUC[:29]]); bosluk = M.SOZLUK[" "]
D = np.fromfile(os.path.join(K, "..", "veri", "egitim.bin"), np.uint8)
def yigin(r):
    X = np.full((a.B, a.L), M.DOLGU, np.int64)
    for i in range(a.B):
        o = r.integers(0, len(D) - 4 * a.L); t = D[o:o + 2 * a.L].tobytes().decode("utf-8", "ignore").replace("\0", "\n"); c = np.frombuffer(t.encode("utf-32-le"), np.uint32); X[i, :min(len(c), a.L)] = kod[np.minimum(c[:a.L], 0x2fff)]
    Y = X.copy(); s = r.random(a.B); X[s < .22] = asc[X[s < .22]]; z = r.random(a.B); X[z < .08] = buy[X[z < .08]]; Y[z < .08] = buy[Y[z < .08]]; q = (z > .08) & (z < .2); X[q] = kuc[X[q]]; Y[q] = kuc[Y[q]]
    hm = harfmi[X]; y = r.random(a.B) < .35; hata = hm & (r.random(X.shape) < .05) & y[:, None]; X[hata] = r.choice(kucler, hata.sum())
    kel = np.cumsum(~hm, 1); ks = kel[:, -1].max() + 1; sec = r.random((a.B, ks)) < .12; m = np.take_along_axis(sec, kel, 1) & hm                           # bütün kelime
    bas = r.random(X.shape) < .025; par = bas.copy()
    for j in range(1, 4): par[:, j:] |= bas[:, :-j] & (r.random((a.B, a.L - j)) < .8)                                                                          # kelime içi parça
    m |= par & (X != M.DOLGU); X[m] = M.MASKE; hed = (X != Y) | ((r.random(X.shape) < .03) & hm); return X.astype(np.int16), np.where(hed & (Y > 1), Y, -100).astype(np.int16)
kuy = queue.Queue(12)
def uret(t):
    r = np.random.default_rng(int(time.time()) * 10 + t)
    while True: kuy.put(yigin(r))
for t in range(3): threading.Thread(target=uret, args=(t,), daemon=True).start()
m = M.Ekin2(a.d, a.n, a.d // 64).to("xpu"); mu = [p for n, p in m.blok.named_parameters() if p.ndim == 2]; mi = {id(p) for p in mu}; di = [p for p in m.parameters() if id(p) not in mi]
O = [Muon(mu, lr=a.lr, momentum=0.95), torch.optim.AdamW(di, lr=1e-3, betas=(.9, .98), weight_decay=0.0)]
for o in O:
    for g in o.param_groups: g["lr0"] = g["lr"]
adim, gecen, bayt = 0, 0.0, 0
if os.path.exists(YOL):
    c = torch.load(YOL, map_location="cpu", weights_only=False); m.load_state_dict(c["model"]); [o.load_state_dict(s) for o, s in zip(O, c["opt"])]; adim, gecen = c["adim"], c["gecen"]; print("devam: adım", adim, "dk", gecen / 60, flush=True)
print(sum(p.numel() for p in m.parameters()) / 1e6, "M parametre", flush=True); t0 = time.time() - gecen; tk = time.time(); ort = []; ts = time.time()
def kaydet(): torch.save({"model": m.state_dict(), "opt": [o.state_dict() for o in O], "adim": adim, "gecen": time.time() - t0, "ayar": m.ayar}, YOL + ".tmp"); os.replace(YOL + ".tmp", YOL)
while True:
    u = (time.time() - t0) / (a.dakika * 60)
    if u >= 1: break
    x, y = (torch.from_numpy(v).to("xpu").long() for v in kuy.get()); lr = min((adim + 1) / 200, 1.0) * (1.0 if u < .5 else max(.02, 2 * (1 - u)))
    for o in O:
        for g in o.param_groups: g["lr"] = g["lr0"] * lr
    with torch.autocast("xpu", dtype=torch.bfloat16): h = m.govde(x); k = F.cross_entropy(m.harf(h).float().flatten(0, 1), y.flatten(), ignore_index=-100)
    k.backward(); gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if adim % 20 == 0 and not torch.isfinite(gn): print("!! NaN gradyan, adım", adim, flush=True); sys.exit(3)
    for o in O: o.step(); o.zero_grad(set_to_none=True)
    adim += 1
    if adim % 10 == 0: ort.append(k.item())
    if adim % 200 == 0: print(f"adım {adim} | {(time.time()-t0)/60:.1f} dk | kayıp {np.mean(ort[-20:]):.4f} | {200*a.B*a.L/(time.time()-ts)/1e3:.0f} K harf/sn | {torch.xpu.max_memory_allocated()/1e9:.1f} GB", flush=True); ts = time.time()
    if time.time() - tk > 300: kaydet(); tk = time.time()
kaydet(); print("bitti", adim, flush=True)
