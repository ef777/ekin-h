"""Bilge-9B tokenizer'ı ile EKİN bölücüsünün bağımsız kıyası. Altın: UD Türkçe ağaç bankalarındaki insan kontrollü kökler
(BOUN, Kenet, IMST; dev+test). Bu etiketler EKİN'in eğitiminde kullanılmadı.   python testler/kiyas.py  -> rapor/kiyas.json"""
import os, sys, re, json, random, collections, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from tokenizers import Tokenizer
from ekin.bolucu import Bolucu
random.seed(0); np.random.seed(0)
torch.xpu.set_per_process_memory_fraction(0.4)
ek = Bolucu.yukle("ekin_bolucu.safetensors", "xpu")
bilge, bpe = Tokenizer.from_file("veri/bilge_tokenizer.json"), Tokenizer.from_file("veri/bpe32k.json")
TR = str.maketrans({"İ": "i", "I": "ı"}); kucuk = lambda s: s.translate(TR).lower()
HARF = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüâîûÂÎÛ]+$")
YUM = {("k", "ğ"), ("k", "g"), ("p", "b"), ("ç", "c"), ("t", "d")}
sozluk = {l.split("\t")[0]: l.rstrip("\n").endswith("H") for l in open("colab/ek_sozluk.tsv", encoding="utf-8")}

def kok_boyu(w, l, upos):
    s, l = kucuk(w), kucuk(l)
    if upos in ("VERB", "AUX") and re.search("m[ae]k$", l) and not s.startswith(l): l = l[:-3]
    c = 0
    while c < min(len(s), len(l)) and s[c] == l[c]: c += 1
    if c == len(l): return c
    if c == len(l) - 1 and c < len(s) and (l[c], s[c]) in YUM: return c + 1        # kulak -> kulağ|ı
    return c if c >= 2 and c >= len(l) - 2 else 0                                  # burun -> burn|u ; uymuyorsa ele

say = collections.Counter(); cumle = []
for yol in sorted(glob.glob("veri/ud/tr_*.conllu")):
    db = os.path.basename(yol)[3:].split("-")[0]
    for blok in open(yol, encoding="utf-8").read().strip().split("\n\n"):
        metin = re.search(r"^# text = (.*)$", blok, re.M).group(1); konum = 0; K = []; son = 0; R = [l.split("\t") for l in blok.split("\n") if l and l[0] != "#"]
        for i, r in enumerate(R):
            if "." in r[0]: continue
            if "-" in r[0]: son = int(r[0].split("-")[1]); lem, up = R[i + 1][2], R[i + 1][3]
            elif int(r[0]) <= son: continue
            else: lem, up = r[2], r[3]
            a = metin.find(r[1], konum)
            if a < 0: say["bulunamadi"] += 1; continue
            konum = a + len(r[1])
            if up in ("PUNCT", "NUM", "SYM", "X") or len(r[1]) < 4 or not HARF.match(r[1]): continue
            k = kok_boyu(r[1], lem, up)
            if k < 2: say["kok_uymadi"] += 1; continue
            kw = kucuk(r[1]); K.append((a, r[1], k, kucuk(lem), up, "yok" if kw not in sozluk else "sakli" if sozluk[kw] else "gorulen"))
        if K: cumle.append((metin, K, db))
say["cumle"] = len(cumle); say["kelime"] = sum(len(c[1]) for c in cumle)
print(dict(say), collections.Counter(k[5] for c in cumle for k in c[1]), flush=True)

def tok(t, M): return [{a for a, b in e.offsets} for e in t.encode_batch(M, add_special_tokens=False)]
def ekin(M, B=32):
    s = sorted(range(len(M)), key=lambda i: len(M[i])); S = [None] * len(M)
    for j in range(0, len(s), B):
        for i, r in zip(s[j:j + B], ek.sinirlar([M[i] for i in s[j:j + B]])): S[i] = r
    return [r[0] for r in S], [r[1] for r in S]
def hepsi(M):
    e1, e2 = ekin(M); return {"Bilge": tok(bilge, M), "BPE32K": tok(bpe, M), "EKIN_kelime": e2, "EKIN_ek": e1}

def olc(S, sec=lambda k, db: True):
    n = ok = ekli = acik = temiz = bol = par = kir = 0; pc = []
    for (m, K, db), s in zip(cumle, S):
        a0 = n; o0 = ok
        for k in K:
            if not sec(k, db): continue
            a, w, r = k[:3]; ic = [p - a for p in s if 0 < p - a < len(w)]
            saglam = not any(p < r for p in ic); n += 1; ok += saglam; bol += bool(ic); par += len(ic) + 1; kir += bool(ic) and not saglam
            if len(w) > r: ekli += 1; acik += r in ic; temiz += saglam and r in ic
        pc.append((n - a0, ok - o0))
    return {"n": n, "kok_saglam": 100 * ok / n, "bolunen": 100 * bol / n, "bolunende_kok_kirik": 100 * kir / max(bol, 1),
            "ekli_n": ekli, "kok_ek_siniri": 100 * acik / max(ekli, 1), "temiz": 100 * temiz / max(ekli, 1), "parca_kelime": par / n}, np.array(pc)

M = [c[0] for c in cumle]; S = hepsi(M); son = {"say": dict(say), "genel": {}, "db": {}, "sozluk": {}, "ozel": {}, "bozuk": {}, "rastgele": {}}
pcs = {}
for ad, s in S.items():
    son["genel"][ad], pcs[ad] = olc(s)
    son["db"][ad] = {d: olc(s, lambda k, db: db == d)[0] for d in ("boun", "kenet", "imst")}
    son["sozluk"][ad] = {d: olc(s, lambda k, db: k[5] == d)[0] for d in ("gorulen", "sakli", "yok")}
    son["ozel"][ad] = olc(s, lambda k, db: k[4] == "PROPN")[0]
    # rastgele taban: kelime içine aynı sayıda sınır, rastgele yere
    rs = []
    for (m, K, db), x in zip(cumle, s):
        y = set()
        for k in K:
            a, w = k[:2]; q = sum(0 < p - a < len(w) for p in x); y |= {a + p for p in random.sample(range(1, len(w)), q)}
        rs.append(y)
    son["rastgele"][ad] = olc(rs)[0]
    # aynı kök farklı çekimlerde aynı ilk parçayla mı başlıyor
    F = collections.defaultdict(dict); T = collections.defaultdict(collections.Counter)
    for (m, K, db), x in zip(cumle, s):
        for a, w, r, l, up, _ in K:
            ic = sorted(p - a for p in x if 0 < p - a < len(w)); kw = kucuk(w); T[w][tuple(ic)] += 1
            F[(l, up)].setdefault(kw, kw[:ic[0]] if ic else kw)
    G = [collections.Counter(v.values()).most_common(1)[0][1] / len(v) for v in F.values() if len(v) >= 4]
    sik = [c for c in T.values() if sum(c.values()) >= 5]
    son["genel"][ad] |= {"ayni_kok_ayni_parca": 100 * float(np.mean(G)), "kok_aile_n": len(G), "tutarlilik": 100 * sum(max(c.values()) for c in sik) / sum(sum(c.values()) for c in sik)}
I = np.random.randint(0, len(cumle), (2000, len(cumle)))
for e in ("EKIN_kelime", "EKIN_ek"):
    f = [100 * (pcs[e][i, 1].sum() / pcs[e][i, 0].sum() - pcs["Bilge"][i, 1].sum() / pcs["Bilge"][i, 0].sum()) for i in I]
    son["genel"][e]["fark_bilge_95"] = [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]
AS = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU"); HB = "abcçdefgğhıijklmnoöprsştuüvyz"
def yazim(c):
    m = list(c[0])
    for k in c[1]:
        p = k[0] + random.randrange(1, len(k[1])); m[p] = random.choice([h for h in HB if h != kucuk(m[p])])
    return "".join(m)
for ad, N in {"aksansiz": [m.translate(AS) for m in M], "BUYUK": [m.replace("i", "İ").upper() for m in M], "yazim_hatasi": [yazim(c) for c in cumle]}.items():
    assert all(len(a) == len(b) for a, b in zip(M, N)) or ad == "BUYUK"; iyi = [len(a) == len(b) for a, b in zip(M, N)]
    tut = cumle; N2 = [n for n, i in zip(N, iyi) if i]; cumle = [c for c, i in zip(tut, iyi) if i]
    son["bozuk"][ad] = {t: olc(s)[0] for t, s in hepsi(N2).items()}; cumle = tut
# parça başına bayt: Türkçe, İngilizce, kod
en = re.findall(r"^# text = (.*)$", open("veri/ud/en_ewt-test.conllu", encoding="utf-8").read(), re.M)
import argparse, json as _j, random as _r
kod = [p for f in (argparse.__file__, _r.__file__, collections.__file__) for p in re.findall(r"(?:.*\n){1,12}", open(f, encoding="utf-8").read()) if p.strip()]
son["sikistirma"] = {}
for ad, N in {"turkce": M, "ingilizce": en, "kod": kod}.items():
    N = [n for n in N if len(n) < 3000]; b = sum(len(n.encode()) for n in N); s = hepsi(N)
    tk = {"Bilge": sum(len(e.ids) for e in bilge.encode_batch(N, add_special_tokens=False)), "BPE32K": sum(len(e.ids) for e in bpe.encode_batch(N, add_special_tokens=False)),
          "EKIN_kelime": sum(map(len, s["EKIN_kelime"])), "EKIN_ek": sum(map(len, s["EKIN_ek"]))}
    son["sikistirma"][ad] = {k: b / v for k, v in tk.items()} | {"bayt": b, "token_kelime": {k: v / sum(len(n.split()) for n in N) for k, v in tk.items()}}
bb = bilge.encode_batch(M, add_special_tokens=False); son["bilge_geri_donus"] = 100 * sum(bilge.decode(e.ids) == m for e, m in zip(bb, M)) / len(M)
son["bilge_sozluk"] = bilge.get_vocab_size()
# yanlış örnekler: iki taraftan da rastgele 25
orn = {}
for ad in ("Bilge", "EKIN_ek"):
    H = []
    for (m, K, db), x in zip(cumle, S[ad]):
        for a, w, r, l, up, d in K:
            ic = sorted(p - a for p in x if 0 < p - a < len(w))
            if any(p < r for p in ic): H.append(("|".join(w[i:j] for i, j in zip([0] + ic, ic + [len(w)])), l, d))
    orn[ad] = random.sample(H, 25)
son["hata_ornek"] = orn
json.dump(son, open("rapor/kiyas.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(son, ensure_ascii=False, indent=None).replace('}, "', '},\n"'))
