"""UDPipe 2 (LINDAT servisi, UD 2.17 modelleri): stanza_olc.py ile aynı cümleler, aynı ölçü, aynı hoşgörü.  python udpipe_olc.py boun [kipler]"""
import sys, os, json, pickle, time, urllib.request, urllib.parse
import unicodedata, numpy as np, ince as I; from veri import *; from olcu import *
paket = sys.argv[1]; kipler = (sys.argv[2] if len(sys.argv) > 2 else "temiz,ascii,hata1,ascii_d,hata1_d").split(","); bolumu = ["test", "dis"]; SINIR = int(os.environ.get("SINIR", 0))
B = bolum(); asc = lambda s: s.translate(I.ASC)
def udpipe(L):
    """-> cümle başına [(baş, son, lemma, tür)]"""
    S = [[] for _ in L]; bas = np.cumsum([0] + [len(x) + 1 for x in L]); d = urllib.parse.urlencode(dict(model=f"turkish-{paket}-ud-2.17-251125", tokenizer="presegmented;ranges", tagger="", data="\n".join(L))).encode()
    for dene in range(4):
        try: y = json.load(urllib.request.urlopen(urllib.request.Request("https://lindat.mff.cuni.cz/services/udpipe/api/process", d), timeout=300))["result"]; break
        except Exception as h: print("yeniden", h, flush=True); time.sleep(10)
    R = [x.split("\t") for x in y.split("\n") if x and x[0] != "#"]; son = 0
    for n, s in enumerate(R):
        if "." in s[0]: continue
        if "-" in s[0]: son = int(s[0].split("-")[1]); lem, tur = R[n + 1][2:4]
        elif s[0] == "1" and "TokenRange" in s[9]: son = 0; lem, tur = s[2:4]
        elif "TokenRange" not in s[9]: continue
        else: lem, tur = s[2:4]
        a, z = map(int, re.search(r"TokenRange=(\d+):(\d+)", s[9]).groups()); i = int(np.searchsorted(bas, a, "right")) - 1; S[i].append((a - bas[i], z - bas[i], lem, tur))
    return S
def bozuk(b, kip):
    d = json.load(open("onarilmis.json", encoding="utf-8")) if kip.endswith("_d") else None; das = None
    if kip == "ascii_d":
        das = iter(d["deasciifier"])
        for bb in ("dev", "test", "dis"):                      # düzeltici çıktısı bu sırayla yazıldı
            if bb == b: break
            for _ in B[bb]: next(das)
    r = np.random.default_rng(0); S = []
    for c in B[b]:
        t, W = I.boz(c, r, kip[:-2] if d else kip); ham = [(t[a:z], g - a) for a, z, g in W]   # g: kelime içi kök sonu
        if kip == "ascii_d": t = next(das)
        elif kip == "hata1_d":
            y, son, YW = [], 0, []
            for a, z, g in W:
                y.append(t[son:a]); n = sum(map(len, y)); w = d["zemberek"].get(kucuk(t[a:z]), t[a:z]); y.append(w); YW.append((n, n + len(w), g)); son = z
            y.append(t[son:]); t, W = "".join(y), YW
        S.append((t, [(a, z) for a, z, _ in W], ham))
    return S
SON = {}
for b in bolumu:
    C = B[b][:SINIR] if SINIR else B[b]
    for kip in kipler:
        S = bozuk(b, kip)[:len(C)]; t0 = time.time(); docs = []
        for j in range(0, len(S), 400): docs += udpipe([s[0] for s in S[j:j+400]]); time.sleep(1)
        satirlar, ORN = [], []
        for i, (c, (t, W, ham), doc) in enumerate(zip(C, S, docs)):
            T = doc
            for k, (a, z), (w0, g) in zip(c.kelimeler, W, ham):
                if len(k.metin) < 4: continue
                tk = next((x for x in T if x[0] <= a < x[1]), None); p, l = -1, ""
                if tk and tk[0] == a and tk[2]:
                    l = kucuk(tk[2]).strip("\"'“”’.,;:!?()") or kucuk(tk[2]); w = t[a:z]
                    l = kucuk(unicodedata.normalize("NFC", tk[2])).strip("\"'“”’.,;:!?()") or l; f = asc if kip == "ascii" else (lambda s: s.replace("ı", "i"))      # i/ı karışması ceza değil
                    p = kok_uzunlugu(f(kucuk(w)), f(l), tk[3])
                    if kip.endswith("_d") and p > 0:            # düzeltilmiş kelimedeki yeri ham kelimeye taşı
                        x, y, o = kucuk(asc(w0)), kucuk(asc(w)), 0
                        while o < min(len(x), len(y)) and x[o] == y[o]: o += 1
                        p = len(x) if p == len(y) else p if p <= o else p + len(x) - len(y)
                g0 = g; tam = f(l) == f(k.lemma) if p != -1 else False
                if not (p == g0 or l == k.lemma) : ORN.append((t[a:z], l, k.lemma))
                satirlar.append((i, k.kok < len(k.metin), p == g0, p == g0 or tam, c.derlem))
        E = [s for s in satirlar if s[1]]; Y = [s for s in satirlar if not s[1]]; o = lambda L, j: 100 * sum(s[j] for s in L) / max(len(L), 1)
        r = dict(ekli=o(E, 3), ekli_kati=o(E, 2), yalin=o(Y, 3), tum=o(satirlar, 3), n_ekli=len(E), sn=time.time() - t0, derlem={d: o([s for s in E if s[4] == d], 3) for d in {s[4] for s in E}})
        SON[f"{b}|{kip}"] = r; print(paket, b, kip, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        if SINIR: print([(x[0], x[1], x[2]) for x in ORN[:14]])
        if not SINIR: pickle.dump((SON, {**(pickle.load(open(f"udpipe_{paket}.pkl", "rb"))[1] if os.path.exists(f"udpipe_{paket}.pkl") else {}), f"{b}|{kip}": satirlar}), open(f"udpipe_{paket}.pkl", "wb"))
