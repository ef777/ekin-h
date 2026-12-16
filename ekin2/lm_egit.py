"""Küçük Türkçe dil modeli, üç tokenizer ile aynı adım/aynı token/aynı hesap. python lm_egit.py <bpe|kok|rast> <tohum> <adim>"""
import os, sys, time, json, re
K = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [K, os.path.dirname(K)]; os.chdir(K)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from egit import Muon
from model import Norm
from veri import kucuk, HARF
ad, tohum, ADIM = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); T, B, V, d, n, h = 384, 40, 16000, 384, 6, 6; YOL = f"lm/{ad}_{tohum}"
torch.xpu.set_per_process_memory_fraction(.65); torch.manual_seed(tohum)
class Blok(nn.Module):
    def __init__(s): super().__init__(); m = 1024; s.n1, s.n2 = Norm(d), Norm(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False); s.qn, s.kn = Norm(d // h), Norm(d // h); s.w1, s.w3, s.w2 = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.w2.weight)
    def forward(s, x, c, si, m):
        b, L, _ = x.shape; q, k, v = s.qkv(s.n1(x)).view(b, L, 3, h, d // h).permute(2, 0, 3, 1, 4)
        def don(t): a, z = t.float().chunk(2, -1); return torch.cat([a * c - z * si, a * si + z * c], -1).to(x.dtype)
        a = (don(s.qn(q)) @ don(s.kn(k)).transpose(-1, -2)).float() * 0.35 + m; x = x + s.o((a.softmax(-1).to(v.dtype) @ v).transpose(1, 2).reshape(b, L, d)); y = s.n2(x); return x + s.w2(F.silu(s.w1(y)) * s.w3(y))
class LM(nn.Module):
    def __init__(s):
        super().__init__(); s.g = nn.Embedding(V, d); nn.init.normal_(s.g.weight, std=.02); s.b = nn.ModuleList(Blok() for _ in range(n)); s.s = Norm(d)
        f = torch.outer(torch.arange(T).float(), 10000.0 ** (-torch.arange(0, d // h, 2).float() / (d // h))); s.register_buffer("c", f.cos()); s.register_buffer("si", f.sin()); s.register_buffer("m", torch.full((T, T), -1e4).triu(1))
    def forward(s, x):
        L = x.shape[1]; z = s.g(x) * 8
        for b in s.b: z = b(z, s.c[:L], s.si[:L], s.m[:L, :L])
        return F.linear(s.s(z), s.g.weight).float()
m = LM().to("xpu"); mu = [p for p in m.b.parameters() if p.ndim == 2]; di = [p for p in m.parameters() if id(p) not in {id(q) for q in mu}]; O = [Muon(mu, lr=.015), torch.optim.AdamW(di, lr=2e-3, betas=(.9, .98), weight_decay=0)]
for o in O:
    for g in o.param_groups: g["lr0"] = g["lr"]
D = np.fromfile(f"lm/{ad}_egitim.bin", np.uint16); E = np.fromfile(f"lm/{ad}_test.bin", np.uint16)
from tokenizers import Tokenizer
tok = Tokenizer.from_file(f"lm/{ad}.json"); cev = {}; bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; j = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + j); j += 1
boy = np.array([len(tok.id_to_token(i)) for i in range(V)]); ac = dict(zip(map(chr, cs), bs)); cozbayt = lambda ids: b"".join(bytes(ac[q] for q in tok.id_to_token(int(i))) for i in ids)
@torch.no_grad()
def nll(x):                                                    # x: token dizisi -> her token için nat (ilk hariç); yarı örtüşen pencereler
    adm = T // 2; y = np.zeros(len(x), np.float64); W = [(s, min(s + T, len(x) - 1)) for s in range(0, max(1, len(x) - 1), adm)]
    for q in range(0, len(W), 64):
        P = W[q:q + 64]; X = np.zeros((len(P), T), np.int64); Y = np.zeros((len(P), T), np.int64)
        for i, (a, b) in enumerate(P): X[i, :b - a] = x[a:b]; Y[i, :b - a] = x[a + 1:b + 1]
        with torch.autocast("xpu", dtype=torch.bfloat16): l = m(torch.from_numpy(X).to("xpu"))
        l = F.cross_entropy(l.transpose(1, 2), torch.from_numpy(Y).to("xpu"), reduction="none").cpu().numpy()
        for i, (a, b) in enumerate(P): s = 0 if a == 0 else T - adm; y[a + 1 + s:b + 1] = l[i, s:b - a]
    return y
def bpb(x): return nll(x).sum() / np.log(2) / boy[x].sum()
adim, bayt, egri, gecen = 0, 0, [], 0.0
if os.path.exists(YOL + ".pt"):
    q = torch.load(YOL + ".pt", map_location="cpu", weights_only=False); m.load_state_dict(q["m"]); [o.load_state_dict(z) for o, z in zip(O, q["o"])]; adim, bayt, egri, gecen = q["adim"], q["bayt"], q["egri"], q["gecen"]; print("devam", adim, flush=True)
print(ad, tohum, sum(p.numel() for p in m.parameters()) / 1e6, "M", flush=True); t0 = time.time() - gecen; kucukE = E[np.searchsorted(np.cumsum(boy[E]), 0):np.searchsorted(np.cumsum(boy[E]), 600_000)]
while adim < ADIM:
    r = np.random.default_rng((tohum, adim)); s = r.integers(0, len(D) - T - 1, B); X = np.stack([D[i:i + T + 1] for i in s]).astype(np.int64); bayt += int(boy[X[:, 1:]].sum()); X = torch.from_numpy(X).to("xpu"); u = adim / ADIM; lr = min((adim + 1) / 150, 1) * (1 if u < .5 else max(.02, 2 * (1 - u)))
    for o in O:
        for g in o.param_groups: g["lr"] = g["lr0"] * lr
    with torch.autocast("xpu", dtype=torch.bfloat16): l = m(X[:, :-1])
    k = F.cross_entropy(l.flatten(0, 1), X[:, 1:].flatten()); k.backward(); gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    for o in O: o.step(); o.zero_grad(set_to_none=True)
    adim += 1
    if adim % 200 == 0 and not np.isfinite(k.item()): print("!! NaN"); sys.exit(3)
    if adim % 500 == 0 or adim == ADIM:
        egri.append((adim, bayt, bpb(kucukE))); print(f"{ad}/{tohum} adım {adim} | {(time.time()-t0)/60:.1f} dk | {bayt/1e6:.0f} MB | BPB {egri[-1][2]:.4f} | {torch.xpu.max_memory_allocated()/1e9:.1f} GB", flush=True)
        if adim % 1000 == 0: torch.save({"m": m.state_dict(), "o": [o.state_dict() for o in O], "adim": adim, "bayt": bayt, "egri": egri, "gecen": time.time() - t0}, YOL + ".tmp"); os.replace(YOL + ".tmp", YOL + ".pt")
# son ölçü: bütün test metni, kelime sıklığına göre kayıp, ünlü uyumu çiftleri
S = {w: int(c) for w, c in (s.rstrip("\n").split("\t") for s in open("lm/kelime.tsv", encoding="utf-8"))}; y = nll(E); ham = cozbayt(E); uc = np.cumsum(boy[E]); G = np.full(len(ham) + 1, 6, np.int8); son = ham.decode("utf-8", "replace"); p = np.zeros(len(son) + 1, np.int64); p[1:] = np.cumsum([1 if c < "\x80" else 2 if c < "ࠀ" else 3 if c < "\U00010000" else 4 for c in son]); GB = np.zeros(7)
ADL = ["hiç", "1-9", "10-99", "100-999", "1000-9999", "10000+", "kelime dışı"]
for w in re.finditer(f"[{HARF}]+", son):
    c = S.get(kucuk(w.group()), 0); g = 0 if c == 0 else min(5, 1 + int(np.log10(c))); a, b = p[w.start()], p[w.end()]; G[a:b] = g; GB[g] += b - a
g = G[uc - 1]; tab = {ADL[i]: {"bit_bayt": float(y[g == i].sum() / np.log(2) / max(GB[i], 1)) if i < 6 else None, "bayt": int(GB[i])} for i in range(7)}
from lm_hazirla import KEL, IS
KOK = {w: int(k) for w, k in (s.rstrip("\n").split("\t") for s in open("lm/kok.tsv", encoding="utf-8"))}; import zlib
def ayir(q):
    w = q.group(); k = KOK.get(kucuk(w), 0)
    if ad == "bpe" or not 0 < k < len(w): return w
    if ad == "rast": k = 1 + zlib.crc32(b"x" + kucuk(w).encode()) % (len(w) - 1)
    return w[:k] + IS + w[k:]
C = json.load(open("lm/cift.json", encoding="utf-8")); nok = tok.encode("\n").ids; P = lambda t: nll(np.array(nok + tok.encode(KEL.sub(ayir, t)).ids)[:T]).sum(); d_ = [(P(c["dogru"]) < P(c["yanlis"]), c["sayi"]) for c in C]
R = {"tokenizer": ad, "tohum": tohum, "adim": ADIM, "bpb": float(y.sum() / np.log(2) / len(ham)), "egri": egri, "egitim_bayt": bayt, "siklik": tab, "uyum": 100 * float(np.mean([a for a, _ in d_])), "uyum_nadir": 100 * float(np.mean([a for a, s in d_ if s < 20])), "uyum_n": len(d_), "dk": (time.time() - t0) / 60}
json.dump(R, open(YOL + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(json.dumps({k: v for k, v in R.items() if k != "egri"}, ensure_ascii=False), flush=True)
