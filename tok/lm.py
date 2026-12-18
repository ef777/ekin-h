"""Dil modeli deneyi (deney_plani.md): aynı model, aynı adım, aynı parça sayısı; yalnız tokenizer değişir.
python tok/lm.py hazirla              -> lm/<ad>_egitim.npy, lm/<ad>_<test>.npz
python tok/lm.py <ad> <tohum> [boy]   -> lm/<ad>_<boy>_<tohum>.json"""
import collections
import json
import os
import re
import sys
import time
import numpy as np
K = os.path.dirname(os.path.abspath(__file__))
os.chdir(K)
sys.path[:0] = [K, os.path.dirname(K), os.path.join(os.path.dirname(K), "v2")]
KOL = {"N8b": "t4/a8b.ekt", "N0": "t4/a0.ekt", "N8": "t4/a8.ekt", "N14": "t4/a14.ekt", "B": "t/B64.ekt", "H": "t3/H64.ekt", "HB": "t/HB64_8.ekt", "HR": "t3/HR64.ekt", "E": "t3/E64.ekt", "G": "../veri/bilge_tokenizer.json", "H128": "t3/H128.ekt", "B128": "t/B128.ekt"}
TEST = {"web": 2_000_000, "wiki": 2_000_000, "haber": 10**9, "bozuk": 2_000_000}
BOY = {"k": (384, 6, 6, 40, 2500), "b": (640, 10, 10, 24, 4000), "h": (384, 6, 6, 40, 1000)}          # boyut, kat, baş, yığın, adım
T = 384
SINIF = ["eğitimde yok", "1-9", "10-99", "100-999", "1000-9999", "10 bin-99 bin", "100 bin+", "kelime dışı"]


class Cevir:
    """İki tür tokenizer'a ortak yüz. Belge ayırıcı: ekin'de 0 baytı, Bilge'de kendi başlangıç işareti (1 bayt sayılır)."""
    def __init__(s, ad):
        if KOL[ad].endswith(".json"):
            from tokenizers import Tokenizer
            s.t = Tokenizer.from_file(KOL[ad])
            s.boy = s.t.get_vocab_size()
            s.bayt = np.array([len(s.t.id_to_token(i)) for i in range(s.boy)], np.int64)
            s.ayir = s.t.token_to_id("<|im_start|>")
            s.toplu = lambda M: [np.array(e.ids, np.uint32) for e in s.t.encode_batch(M, add_special_tokens=False)]
        else:
            from ekintok import Tokenizer
            s.t = Tokenizer(KOL[ad])
            s.boy, s.ayir, s.toplu = len(s.t), 0, s.t.toplu
            s.bayt = np.array([len(s.t.coz_bayt([i])) for i in range(s.boy)], np.int64)
        s.bayt[s.ayir] = 1

    def akis(s, M):
        """belgeler -> tek dizi (her belge ayırıcıyla başlar) ve belge sınırları"""
        D = s.toplu(M)
        L = np.array([len(d) + 1 for d in D])
        y = np.empty(L.sum(), np.uint32)
        b = np.concatenate([[0], np.cumsum(L)])
        for i, d in zip(b, D):
            y[i] = s.ayir
            y[i + 1:i + 1 + len(d)] = d
        return y, b


def hazirla():
    os.makedirs("lm", exist_ok=True)
    r = np.random.default_rng(0)
    M, n = [], 0
    ham = np.memmap("egitim_tok.bin", np.uint8, "r")
    s = np.flatnonzero(ham == 0)
    s = np.concatenate([[-1], s])
    for i in r.permutation(len(s) - 1):
        M.append(bytes(ham[s[i] + 1:s[i + 1]]).decode())
        n += s[i + 1] - s[i]
        if n > 600e6:
            break
    print(len(M), "belge", n / 1e6, "MB", flush=True)
    TS = {}
    for t, en in TEST.items():
        D, n = [], 0
        for x in open(f"t_{t}.bin", "rb").read().split(b"\0"):
            if x and n < en:
                D.append(x.decode())
                n += len(x)
        TS[t] = D
    from ekin3.veri import kucuk
    S = collections.Counter()                                       # sıklık, modellerin gördüğü 600 MB'ta sayılır
    for m in M:
        S.update(map(kucuk, re.findall(r"[^\W\d_]+", m)))
    for t in ("web", "wiki"):
        ham = b"".join(b"\0" + x.encode() for x in TS[t])
        metin, g = ham.decode(), np.full(len(ham), 7, np.int8)
        p = np.concatenate([[0], np.cumsum([len(h.encode()) for h in metin])])
        for w in re.finditer(r"[^\W\d_]+", metin):
            n = S[kucuk(w.group())]
            g[p[w.start()]:p[w.end()]] = min(6, len(str(n))) if n else 0
        np.save(f"lm/sinif_{t}.npy", g)
        print(t, np.bincount(g, minlength=8), flush=True)
    for ad in sys.argv[2:] or KOL:
        c = Cevir(ad)
        y, _ = c.akis(M)
        assert abs(c.bayt[y].sum() / sum(len(m.encode()) + 1 for m in M) - 1) < (1e-3 if ad == "N8b" else 1e-12), ad
        np.save(f"lm/{ad}_egitim.npy", y)
        for t, D in TS.items():
            z, b = c.akis(D)
            np.savez(f"lm/{ad}_{t}.npz", ids=z, sinir=b)
            assert abs(c.bayt[z].sum() / sum(len(m.encode()) + 1 for m in D) - 1) < (1e-3 if ad == "N8b" else 1e-12)      # büyük harf işaretinde i/ı boyları oynar
        print(ad, c.boy, "sözlük", len(y), "parça", round(c.bayt[y].sum() / len(y), 3), "bayt/parça", flush=True)


def kosu(ad, tohum, boy):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from egit import Muon
    from model import Norm
    d, n, h, B, ADIM = BOY[boy]
    YOL = f"lm/{ad}_{boy}_{tohum}"
    if os.path.exists(YOL + ".json"):
        return print(YOL, "zaten var")
    torch.xpu.set_per_process_memory_fraction(.75)
    torch.manual_seed(tohum)
    tam, (ad, _, oz) = ad, ad.partition("+")                          # "H+F": akrabalık tablosu, "H+Fk": aynı tablo, satırları karışık (denetim)
    c = Cevir(ad)
    V, bayt_t = c.boy, c.bayt
    if oz:
        q = np.load(f"t4/{ad}_{oz[:2] if oz[1:2] in '234' else 'F'}.npz")
        tab, NO = q["tablo"], len(q["ad"]) + 1
        if oz.endswith("k"):
            tab = tab[np.random.default_rng(0).permutation(V)]

    DILIM = 2 ** 26 // V

    class Bedel(torch.autograd.Function):
        """Çıktı katmanı + çapraz entropi. Sözlük ekseni büyük olduğundan değer ve türev dilim dilim, tek geçişte hesaplanır."""
        @staticmethod
        def forward(c, z, W, y):
            zb, Wb, G, gW, top = z.to(torch.bfloat16), W.to(torch.bfloat16), [], torch.zeros_like(W), 0.0
            for a, b in zip(zb.split(DILIM), y[:, None].split(DILIM)):
                lp = (a @ Wb.T).float().log_softmax(-1)
                top = top - lp.gather(1, b).sum()
                g = lp.exp_().scatter_add_(1, b, torch.full_like(b, -1.0, dtype=torch.float32)).to(torch.bfloat16)
                G.append((g @ Wb).float())
                gW += (g.T @ a).float()
            c.save_for_backward((torch.cat(G) / len(y)).to(z.dtype), gW / len(y))
            return top / len(y)

        @staticmethod
        def backward(c, g):
            a, b = c.saved_tensors
            return a * g, b * g, None

    class Blok(nn.Module):
        def __init__(s):
            super().__init__()
            m = d * 8 // 3 // 64 * 64
            s.n1, s.n2, s.qn, s.kn = Norm(d), Norm(d), Norm(d // h), Norm(d // h)
            s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
            s.w1, s.w3, s.w2 = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False)
            nn.init.zeros_(s.o.weight)
            nn.init.zeros_(s.w2.weight)

        def forward(s, x, co, si, m):
            b, L, _ = x.shape
            q, k, v = s.qkv(s.n1(x)).view(b, L, 3, h, d // h).permute(2, 0, 3, 1, 4)

            def don(t):
                a, z = t.float().chunk(2, -1)
                return torch.cat([a * co - z * si, a * si + z * co], -1).to(x.dtype)
            a = (don(s.qn(q)) @ don(s.kn(k)).transpose(-1, -2)).float() * .35 + m
            x = x + s.o((a.softmax(-1).to(v.dtype) @ v).transpose(1, 2).reshape(b, L, d))
            y = s.n2(x)
            return x + s.w2(F.silu(s.w1(y)) * s.w3(y))

    class LM(nn.Module):
        def __init__(s):
            super().__init__()
            s.g = nn.Embedding(V, d)
            nn.init.normal_(s.g.weight, std=.02)
            if oz:
                s.f = nn.Parameter(torch.zeros(NO, d))
                s.register_buffer("tab", torch.from_numpy(tab.astype(np.int64)), persistent=False)
            s.b = nn.ModuleList(Blok() for _ in range(n))
            s.s = Norm(d)
            f = torch.outer(torch.arange(T).float(), 10000.0 ** (-torch.arange(0, d // h, 2).float() / (d // h)))
            s.register_buffer("c", f.cos())
            s.register_buffer("si", f.sin())
            s.register_buffer("m", torch.full((T, T), -1e4).triu(1))

        def W(s):
            """gömme tablosu: parçanın kendisi + özelliklerinin toplamı"""
            if not oz:
                return s.g.weight
            if getattr(s, "sabit", None) is not None:
                return s.sabit
            f, w = s.f.index_fill(0, torch.zeros(1, dtype=torch.long, device=s.f.device), 0), s.g.weight
            for j in range(s.tab.shape[1]):                          # sütun sütun: bellek sözlük x en kadar şişmesin
                w = w + F.embedding(s.tab[:, j], f)
            return w

        def forward(s, x, W=None):
            L = x.shape[1]
            z = F.embedding(x, s.W() if W is None else W) * 8
            for b in s.b:
                z = b(z, s.c[:L], s.si[:L], s.m[:L, :L])
            return s.s(z)

        @torch.no_grad()
        def bedel(s, z, y):
            """parça başına nat (ölçüm)"""
            W = s.W()
            return torch.cat([F.cross_entropy(F.linear(a, W).float(), b, reduction="none") for a, b in zip(z.flatten(0, 1).split(DILIM), y.flatten().split(DILIM))]).view(y.shape)

    m = LM().to("xpu")
    mu = [p for p in m.b.parameters() if p.ndim == 2]
    di = [p for p in m.parameters() if id(p) not in {id(q) for q in mu}]
    O = [Muon(mu, lr=.015), torch.optim.AdamW(di, lr=2e-3, betas=(.9, .98), weight_decay=0)]
    for o in O:
        for g in o.param_groups:
            g["lr0"] = g["lr"]
    D = np.load(f"lm/{ad}_egitim.npy")

    @torch.no_grad()
    def nll(x):
        """her parça için nat (ilk hariç); yarı örtüşen pencereler"""
        x, adm, y = x.astype(np.int64), T // 2, np.zeros(len(x))
        W = [(s, min(s + T, len(x) - 1)) for s in range(0, max(1, len(x) - 1), adm)]
        for q in range(0, len(W), 32):
            P = W[q:q + 32]
            X, Y = np.zeros((len(P), T), np.int64), np.zeros((len(P), T), np.int64)
            for i, (a, b) in enumerate(P):
                X[i, :b - a], Y[i, :b - a] = x[a:b], x[a + 1:b + 1]
            with torch.autocast("xpu", dtype=torch.bfloat16):
                l = m.bedel(m(torch.from_numpy(X).to("xpu")), torch.from_numpy(Y).to("xpu")).cpu().numpy()
            for i, (a, b) in enumerate(P):
                s = 0 if a == 0 else T - adm
                y[a + 1 + s:b + 1] = l[i, s:b - a]
        return y

    adim, bayt, egri, gecen = 0, 0, [], 0.0
    if os.path.exists(YOL + ".pt"):
        q = torch.load(YOL + ".pt", map_location="cpu", weights_only=False)
        m.load_state_dict({k: v for k, v in q["m"].items() if k != "tab"})
        for o, z in zip(O, q["o"]):
            o.load_state_dict(z)
        adim, bayt, egri, gecen = q["adim"], q["bayt"], q["egri"], q["gecen"]
    print(tam, boy, tohum, f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f} M parametre ({sum(p.numel() for p in m.b.parameters()) / 1e6:.1f} M gövde)", "devam" if adim else "", flush=True)
    t0, dev = time.time() - gecen, np.load(f"lm/{ad}_web.npz")["ids"]
    dev = dev[:np.searchsorted(np.cumsum(bayt_t[dev]), 500_000)]
    if os.environ.get("HIZ"):
        ADIM = 60
    while adim < ADIM:
        r = np.random.default_rng((tohum, adim))
        X = np.stack([D[i:i + T + 1] for i in r.integers(0, len(D) - T - 1, B)]).astype(np.int64)
        bayt += int(bayt_t[X[:, 1:]].sum())
        X, u = torch.from_numpy(X).to("xpu"), adim / ADIM
        lr = min((adim + 1) / 150, 1) * (1 if u < .5 else max(.02, 2 * (1 - u)))
        for o in O:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr
        with torch.autocast("xpu", dtype=torch.bfloat16):
            W = m.W()
            k = Bedel.apply(m(X[:, :-1], W).flatten(0, 1), W, X[:, 1:].flatten())
        k.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o in O:
            o.step()
            o.zero_grad(set_to_none=True)
        adim += 1
        if os.environ.get("HIZ") and adim in (10, 30, 50):
            torch.xpu.synchronize()
            print(adim, round(time.time() - t0, 2), "sn", round(torch.xpu.max_memory_allocated() / 1e9, 1), "GB", k.item(), flush=True)
            if adim == 50:
                return
        if adim % 200 == 0 and not np.isfinite(k.item()):
            sys.exit("!! NaN")
        if adim % 500 == 0 or adim == ADIM:
            egri.append((adim, bayt, float(nll(dev).sum() / np.log(2) / bayt_t[dev].sum())))
            print(f"{tam}/{boy}/{tohum} adım {adim} | {(time.time() - t0) / 60:.1f} dk | {bayt / 1e6:.0f} MB | BPB {egri[-1][2]:.4f} | {torch.xpu.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            if adim % 1000 == 0:
                torch.save({"m": m.state_dict(), "o": [o.state_dict() for o in O], "adim": adim, "bayt": bayt, "egri": egri, "gecen": time.time() - t0}, YOL + ".tmp")
                os.replace(YOL + ".tmp", YOL + ".pt")
    with torch.no_grad():
        m.sabit = m.W()                                             # eğitim bitti: toplam bir kez hesaplanır

    @torch.no_grad()
    def kisa(L):
        """kısa dizilerin toplam bedeli, toplu"""
        S, o = sorted(range(len(L)), key=lambda i: len(L[i])), np.zeros(len(L))
        for q in range(0, len(S), 64):
            G = S[q:q + 64]
            u = max(len(L[i]) for i in G) - 1
            X, Y = np.zeros((len(G), u), np.int64), np.zeros((len(G), u), np.int64)
            for j, i in enumerate(G):
                X[j, :len(L[i]) - 1], Y[j, :len(L[i]) - 1] = L[i][:-1], L[i][1:]
            with torch.autocast("xpu", dtype=torch.bfloat16):
                l = m.bedel(m(torch.from_numpy(X).to("xpu")), torch.from_numpy(Y).to("xpu")).cpu().numpy()
            for j, i in enumerate(G):
                o[i] = l[j, :len(L[i]) - 1].sum()
        return o
    R = {"tokenizer": tam, "sozluk": V, "boy": boy, "tohum": tohum, "adim": ADIM, "egitim_bayt": bayt, "egri": egri, "dk": (time.time() - t0) / 60, "bpb": {}, "belge": {}}
    for t in TEST:
        z = np.load(f"lm/{ad}_{t}.npz")
        y, b = nll(z["ids"]) / np.log(2), z["sinir"][:-1]
        B_ = np.add.reduceat(bayt_t[z["ids"]], b)
        R["bpb"][t], R["belge"][t] = float(y.sum() / B_.sum()), [np.round(np.add.reduceat(y, b), 2).tolist(), B_.tolist()]
        if t in ("web", "wiki"):                                     # parçanın bedeli baytlarına eşit dağıtılır, baytlar kelime sıklığına göre toplanır
            n, sinif = bayt_t[z["ids"]], np.load(f"lm/sinif_{t}.npy")
            if n.sum() != len(sinif):
                continue
            top, say = np.bincount(sinif, np.repeat(y / n, n), 8), np.bincount(sinif, minlength=8)
            R.setdefault("siklik", {})[t] = {SINIF[i]: [float(top[i] / say[i]), int(say[i])] for i in range(8) if say[i]}
    for ad_, dosya in (("uyum", "../v2/lm/cift.json"), ("ek_sirasi", "lm/ek_sirasi.json")):
        C = json.load(open(dosya, encoding="utf-8"))
        M = c.toplu([x[k] for x in C for k in ("dogru", "yanlis")])
        P = kisa([np.concatenate([[c.ayir], z])[:T].astype(np.int64) for z in M])
        R[ad_] = 100 * float(np.mean([a < b for a, b in zip(P[::2], P[1::2])]))
    json.dump(R, open(YOL + ".json", "w", encoding="utf-8"), ensure_ascii=False)
    print("SONUÇ", tam, boy, tohum, R["bpb"], "uyum", round(R["uyum"], 2), "ek sırası", round(R["ek_sirasi"], 2), flush=True)
    if os.path.exists(YOL + ".pt"):
        os.remove(YOL + ".pt")


if __name__ == "__main__":
    hazirla() if sys.argv[1] == "hazirla" else kosu(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "k")
