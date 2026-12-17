"""lm/*.json -> özet tablo, tohumlar arası Welch testi, belge üzerinde eşlenik yeniden örnekleme.   -> sonuc.json"""
import collections, glob, json, math, os
import numpy as np
K = os.path.dirname(os.path.abspath(__file__))
R = collections.defaultdict(list)
for y in sorted(glob.glob(os.path.join(K, "lm", "*_[kbh]_[0-9].json"))):
    d = json.load(open(y, encoding="utf-8")); R[d["boy"], d["tokenizer"]].append(d)


def welch(a, b):
    """iki yönlü p (t dağılımı, sayısal toplam)"""
    a, b = np.array(a), np.array(b)
    if len(a) < 2 or len(b) < 2: return None
    u, v = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t, n = abs(a.mean() - b.mean()) / math.sqrt(u + v), (u + v) ** 2 / (u * u / (len(a) - 1) + v * v / (len(b) - 1))
    x = np.linspace(0, t, 200001); y = (1 + x * x / n) ** (-(n + 1) / 2) * math.exp(math.lgamma((n + 1) / 2) - math.lgamma(n / 2)) / math.sqrt(n * math.pi)
    return float(max(0, 1 - 2 * np.trapezoid(y, x)))


def belge(L, t):
    """tohumların ortalaması: her belgenin biti ve baytı"""
    return np.mean([d["belge"][t][0] for d in L], 0), np.array(L[0]["belge"][t][1], float)


r, SON = np.random.default_rng(0), {}
for boy in ("h", "k", "b"):
    A = [a for a in ("B", "E", "H", "HB", "HR", "G", "H128") if (boy, a) in R]
    if not A: continue
    print(f"\n== boy {boy}")
    for a in A:
        L = R[boy, a]; o = {t: np.mean([d["bpb"][t] for d in L]) for t in L[0]["bpb"]}
        s = {t: np.std([d["bpb"][t] for d in L], ddof=1) if len(L) > 1 else 0 for t in o}
        print(f"{a:5s} n={len(L)} sözlük {L[0]['sozluk']:6d} gördüğü {np.mean([d['egitim_bayt'] for d in L]) / 1e6:.0f} MB | " + " ".join(f"{t} {o[t]:.4f}±{s[t]:.4f}" for t in o) + f" | uyum {np.mean([d['uyum'] for d in L]):.2f} ek sırası {np.mean([d['ek_sirasi'] for d in L]):.2f}")
        SON[f"{boy}|{a}"] = {"n": len(L), "sozluk": L[0]["sozluk"], "bpb": o, "ss": s, "mb": float(np.mean([d["egitim_bayt"] for d in L]) / 1e6), "uyum": float(np.mean([d["uyum"] for d in L])), "ek_sirasi": float(np.mean([d["ek_sirasi"] for d in L])),
                              "siklik": {t: {k: float(np.mean([d["siklik"][t][k][0] for d in L])) for k in L[0]["siklik"][t]} for t in L[0]["siklik"]}}
    for a, b in (("H", "B"), ("HB", "B"), ("E", "B"), ("H", "HB"), ("H", "HR"), ("H", "G"), ("B", "G"), ("H128", "G")):
        if a not in A or b not in A: continue
        print(f"{a} - {b}:", end=" ")
        for t in R[boy, a][0]["bpb"]:
            x, y = [d["bpb"][t] for d in R[boy, a]], [d["bpb"][t] for d in R[boy, b]]
            (p, n), (q, _) = belge(R[boy, a], t), belge(R[boy, b], t)
            o = [(p[i].sum() - q[i].sum()) / q[i].sum() * 100 for i in r.integers(0, len(n), (2000, len(n)))]
            w = welch(x, y); f = 100 * (np.mean(x) / np.mean(y) - 1)
            SON[f"{boy}|{a}-{b}|{t}"] = {"yuzde": f, "p": w, "belge95": [float(v) for v in np.percentile(o, [2.5, 97.5])], "hepsi_ayni_yon": bool(max(x) < min(y) or min(x) > max(y))}
            print(f"{t} %{f:+.2f} (p={'-' if w is None else format(w, '.4f')}, [{np.percentile(o, 2.5):+.2f} {np.percentile(o, 97.5):+.2f}])", end=" | ")
        print()
    print("kelime sıklığına göre (web), B'ye göre % fark:")
    for a in A:
        if a != "B" and "B" in A:
            x, y = SON[f"{boy}|{a}"]["siklik"]["web"], SON[f"{boy}|B"]["siklik"]["web"]
            print(f"  {a:5s}" + " ".join(f"{k}: {100 * (x[k] / y[k] - 1):+.1f}" for k in x))
json.dump(SON, open(os.path.join(K, "sonuc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
