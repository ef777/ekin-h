"""Kök bütünlüğü, ek sınırı F1, bölme tutarlılığı (EKİN vs Bilge vs BPE32K) + aynı doğrulama metninde BPB (EKİN vs kontrol).
  calistir.bat -u testler/kok_olc.py <ekin.pt>
Altın: zeyrek (Zemberek portu). Belirsiz kelimede her tokenizer için en uyumlu çözümleme alınır (hepsine eşit hoşgörü)."""
import os, sys, re, logging, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.WARNING)
import numpy as np, torch, zeyrek
from tokenizers import Tokenizer
import egit
from ekin.model import EkinH, EkinAyar, Asama, KontrolTransformer, KontrolAyar
torch.xpu.set_per_process_memory_fraction(0.5)
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
ay = ck.get("ayar") or ck["d"]["ayar"]
m = EkinH(EkinAyar(**{k: tuple(v) if isinstance(v, list) else v for k, v in ay.items()})).to("xpu").eval()
m.load_state_dict(ck["model"])
v = np.fromfile(os.path.join(egit.VERI, "dogrulama.bin"), dtype=np.uint8)
belgeler = [d[:2000].decode("utf-8", "ignore") for d in v.tobytes().split(b"\x00") if len(d) > 300][:300]

@torch.no_grad()
def ekin_sinir(metin):
    b = metin.encode(); kayit = []
    hk = [mod.yon.register_forward_hook(lambda mo, i, o: kayit.append(o[1][0].cpu())) for mod in m.modules() if isinstance(mod, Asama)]
    with torch.autocast("xpu", dtype=torch.bfloat16): m(torch.tensor([list(b)], device="xpu"))
    for h in hk: h.remove()
    pos = torch.nonzero(kayit[0]).flatten().tolist()
    ust = {pos[j] for j, s in enumerate(kayit[1][:len(pos)].tolist()) if s}
    b2c, c = {}, 0
    for ch in metin: b2c[c] = len(b2c); c += len(ch.encode())
    return {b2c[p] for p in pos}, {b2c[p] for p in ust}
def tok_sinir(t, metin): return {a for a, b in t.encode(metin, add_special_tokens=False).offsets}
bilge = Tokenizer.from_file(os.path.join(egit.VERI, "bilge_tokenizer.json")); bpe = Tokenizer.from_file(os.path.join(egit.VERI, "bpe32k.json"))

an = zeyrek.MorphAnalyzer(); onbellek = {}
def altin(w):
    if w not in onbellek:
        s = set()
        try:
            for p in an._parse(w):
                y = [x[1] for x in p.morphemes if x[1]]
                if "".join(y) == w.replace("İ", "i").replace("I", "ı").lower():
                    s.add((len(y[0]), tuple(np.cumsum([len(q) for q in y])[:-1].tolist())))
        except Exception: pass
        onbellek[w] = s
    return onbellek[w]

adlar = ["Bilge", "BPE32K", "EKIN asama-2", "EKIN asama-1", "EKIN a1 (1 harf geri)", "EKIN a2 (1 harf geri)"]
st = {a: collections.Counter() for a in adlar}; tut = {a: collections.defaultdict(collections.Counter) for a in adlar}
for d in belgeler:
    s1, s2 = ekin_sinir(d)
    S = dict(zip(adlar, [tok_sinir(bilge, d), tok_sinir(bpe, d), s2, s1, {p - 1 for p in s1}, {p - 1 for p in s2}]))
    for mt in re.finditer(r"[A-Za-zÇĞİÖŞÜçğıöşüâîû]+", d):
        w, a = mt.group(), mt.start()
        if len(w) < 4: continue
        g = altin(w)
        for ad in adlar:
            ic = frozenset(p - a for p in S[ad] if 0 < p - a < len(w))
            tut[ad][w][ic] += 1
            if not g: continue
            c = st[ad]; c["n"] += 1; c["ic"] += len(ic)
            c["kok"] += any(not any(0 < p < k for p in ic) for k, _ in g)
            best = max(g, key=lambda t: (2 * len(ic & set(t[1])) / max(len(ic) + len(t[1]), 1), -len(t[1])))
            c["tp"] += len(ic & set(best[1])); c["p"] += len(ic); c["r"] += len(best[1])
print(f"{'':24s} kelime | kok bolunmemis | ek siniri P / R / F1 | kelime ici bolme | tutarlilik")
for ad in adlar:
    c = st[ad]; P, R = c["tp"] / max(c["p"], 1), c["tp"] / max(c["r"], 1)
    sik = [x for x in tut[ad].values() if sum(x.values()) >= 5]
    t = sum(max(x.values()) for x in sik) / sum(sum(x.values()) for x in sik)
    print(f"{ad:24s} {c['n']:6d} | %{100*c['kok']/c['n']:5.1f} | {P:.3f} / {R:.3f} / {2*P*R/max(P+R,1e-9):.3f} | {c['ic']/c['n']:.2f} | %{100*t:.1f}", flush=True)
for L in (2048, 4096): print(f"EKIN BPB yerel dogrulama (1 MB, L={L}): {egit.degerlendir_ekin(m, L, B=4):.4f}", flush=True)
del m; torch.xpu.empty_cache()
kc = torch.load(os.path.join(egit.VERI, "..", "kosular", "kontrol_B16_2223", "son.pt"), map_location="cpu", weights_only=False)
km = KontrolTransformer(KontrolAyar(**kc["ayar"])).to("xpu"); km.load_state_dict(kc["model"])
print(f"Kontrol BPB ayni metin (T=512): {egit.degerlendir_kontrol(km, bpe, 512):.4f}")
