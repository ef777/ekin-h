"""Stanza (UD ile eğitilmiş sinir ağı) aynı cümleler, aynı ölçü.  python stanza_olc.py <paket> [temiz,ascii,hata1,ascii_d,hata1_d]
Kök sonu: Stanza'nın lemması altın etiketle aynı fonksiyondan (kok_uzunlugu) geçer. Lemma altın lemmaya eşitse her durumda doğru sayılır
(bozuk yazıda lemmayı düzeltmesi ceza değil). _d: klasik rakiplere verilen aynı yazım düzelticinin çıktısı üzerinde."""
import sys, os, json, pickle, time; sys.path.insert(0, "stanza_lib")
import unicodedata, numpy as np, stanza
from stanza.pipeline.core import DownloadMethod
import ince as I; from veri import *; from olcu import *
paket = sys.argv[1]; kipler = (sys.argv[2] if len(sys.argv) > 2 else "temiz,ascii,hata1,ascii_d,hata1_d").split(",")
bolumu = (sys.argv[3] if len(sys.argv) > 3 else "test,dis").split(","); SINIR = int(os.environ.get("SINIR", 0))
KOD = "stanza_model"; B = bolum(); asc = lambda s: s.translate(I.ASC)
stanza.download("tr", model_dir=KOD, package=paket, processors="tokenize,mwt,pos,lemma" if paket.split("_")[0] in ("imst", "boun", "default") else "tokenize,pos,lemma", verbose=False)
nlp = stanza.Pipeline("tr", dir=KOD, package=paket, processors="tokenize,mwt,pos,lemma" if paket.split("_")[0] in ("imst", "boun", "default") else "tokenize,pos,lemma", tokenize_no_ssplit=True, use_gpu=False, verbose=False, download_method=DownloadMethod.REUSE_RESOURCES)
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
        for j in range(0, len(S), 200): docs += nlp.bulk_process([stanza.Document([], text=s[0]) for s in S[j:j+200]])
        satirlar, ORN = [], []
        for i, (c, (t, W, ham), doc) in enumerate(zip(C, S, docs)):
            T = [(tk.start_char, tk.end_char, tk.words[0].lemma or "", tk.words[0].upos) for s in doc.sentences for tk in s.tokens]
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
        if not SINIR: pickle.dump((SON, {**(pickle.load(open(f"stanza_{paket}.pkl", "rb"))[1] if os.path.exists(f"stanza_{paket}.pkl") else {}), f"{b}|{kip}": satirlar}), open(f"stanza_{paket}.pkl", "wb"))
