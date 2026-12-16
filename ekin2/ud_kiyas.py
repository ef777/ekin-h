"""EKİN-2 ile UDPipe/Stanza eşlenik fark (cümle bazında yeniden örnekleme)"""
import pickle, json, numpy as np, torch; torch.xpu.set_per_process_memory_fraction(.6)
import son_olc as S, ince as I; m = S.yukle("son1.pt"); O = {}; r = np.random.default_rng(0)
K = {(a, p): pickle.load(open(f"{a}_{p}.pkl", "rb"))[1] for a in ("udpipe", "stanza") for p in ("boun", "imst", "kenet")}
def fark(a, b, ad):
    n = a[:, 0].max() + 1; e = a[:, 1] == 1; t = np.bincount(a[e, 0], minlength=n); d = np.bincount(a[e, 0], a[e, 2] - b[e, 2].astype(float), n); y = [(lambda q: 100 * d[q].sum() / t[q].sum())(r.integers(0, n, n)) for _ in range(2000)]
    O[ad] = dict(ekin=100 * a[e, 2].mean(), rakip=100 * b[e, 2].mean(), fark=100 * d.sum() / t.sum(), alt=np.percentile(y, 2.5), ust=np.percentile(y, 97.5)); print(f"{ad:42s}", {k: round(float(v), 2) for k, v in O[ad].items()}, flush=True)
for b in ("test", "dis"):
    C = S.B[b]; D = [c.derlem for c in C]
    for kip in ("temiz", "ascii", "hata1"):
        X = S.logla(S.ort([I.puanla(m, C, kip)])); T = S.tablo(C, S.enb(X), None if kip == "temiz" else X)[:, :3].astype(int)
        for a in ("udpipe", "stanza"):
            for ek in ([""] if kip == "temiz" else ["", "_d"]):
                for p in ("boun", "imst", "kenet") + (("eş derlem",) if b == "test" else ()):
                    g = lambda q: np.array([x[:2] + (x[3],) for x in K[a, q][f"{b}|{kip}{ek}"]]).astype(int)
                    if p == "eş derlem":
                        G = {q: g(q) for q in ("boun", "imst", "kenet")}; Y = G["boun"].copy(); der = np.array([D[i] for i in Y[:, 0]])
                        for q in G: Y[der == q] = G[q][der == q]
                    else: Y = g(p)
                    assert (Y[:, :2] == T[:, :2]).all(); fark(T, Y, f"{b}|{kip}{ek}|{a} {p}")
json.dump(O, open("ud_kiyas.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
