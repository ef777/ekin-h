"""EKİN v2 ortak veri: UD derlemleri, altın kök sınırı, eğitim/geliştirme/test ayrımı, zeyrek önbelleği.

Ayrım: eğitim = bütün Türkçe UD derlemlerinin train bölümleri; geliştirme = BOUN+Kenet+IMST dev (ayar ve model seçimi);
test = BOUN+Kenet+IMST test; dış test = PUD + GB (hiç eğitime girmez, ayrı işaretleme ekipleri).
Dev/test/dış testte metni geçen cümleler eğitimden atılır."""
import collections, glob, logging, os, pickle, re, sys, time
from multiprocessing import Pool

BURASI = os.path.dirname(os.path.abspath(__file__))
UD = os.path.join(BURASI, "..", "veri", "ud", "egitim")
TR = str.maketrans({"İ": "i", "I": "ı"})
HARF = "A-Za-zÇĞİÖŞÜçğıöşüâîûÂÎÛ"
YALNIZ_HARF = re.compile(f"[{HARF}]+$")
YUMUSAMA = {("k", "ğ"), ("k", "g"), ("p", "b"), ("ç", "c"), ("t", "d")}
UNLU = set("aeıioöuüâîû")
Kelime = collections.namedtuple("Kelime", "bas metin kok lemma tur")      # kok: kökün harf sayısı (0 = ölçme)
Cumle = collections.namedtuple("Cumle", "metin kelimeler derlem")
kucuk = lambda s: s.translate(TR).lower()


def kok_uzunlugu(kelime, lemma, tur):
    """Kökün kelimede kaç harf sürdüğü. v1'den farkı: ünlü düşmesi (kısım->kısm|ı) ve ünsüz ikizleşmesi (hak->hakk|ı) doğru sayılır."""
    s, l = kucuk(kelime), kucuk(lemma)
    if tur in ("VERB", "AUX") and re.search("m[ae]k$", l) and not s.startswith(l):
        l = l[:-3]
    o = 0
    while o < min(len(s), len(l)) and s[o] == l[o]:
        o += 1
    if o == len(l):
        if o + 1 < len(s) and s[o] == l[-1] and l[-1] in "ksfrbzvp" and s[o + 1] in UNLU:
            return o + 1                                                  # hak -> hakk|ı
        return o
    if o == len(l) - 1 and o < len(s) and (l[o], s[o]) in YUMUSAMA:
        return o + 1                                                      # kulak -> kulağ|ı
    if o == len(l) - 2 and o < len(s) and l[o] in UNLU and (s[o] == l[o + 1] or (l[o + 1], s[o]) in YUMUSAMA):
        return o + 1                                                      # burun -> burn|u, kayıp -> kayb|ı
    return o if o >= max(2, len(l) - 2) else 0


def oku(yol):
    derlem, C = os.path.basename(yol).split("-")[0], []
    for blok in open(yol, encoding="utf-8").read().strip().split("\n\n"):
        m = re.search(r"^# text = (.*)$", blok, re.M)
        if not m:
            continue
        metin, R = m.group(1), [s.split("\t") for s in blok.split("\n") if s and s[0] != "#"]
        konum, son, K = 0, 0, []
        for i, s in enumerate(R):
            if "." in s[0]:
                continue
            if "-" in s[0]:
                son = int(s[0].split("-")[1]); lemma, tur = R[i + 1][2:4]
            elif int(s[0]) <= son:
                continue
            else:
                lemma, tur = s[2:4]
            a = metin.find(s[1], konum)
            if a < 0:
                continue
            konum = a + len(s[1])
            if tur in ("PUNCT", "NUM", "SYM", "X") or len(s[1]) < 2 or not YALNIZ_HARF.match(s[1]) or lemma in ("_", ""):
                continue
            k = kok_uzunlugu(s[1], lemma, tur)
            if k >= 2 or (k == 1 and len(kucuk(lemma)) == 1):
                K.append(Kelime(a, s[1], k, kucuk(lemma), tur))
        if K:
            C.append(Cumle(metin, K, derlem))
    return C


def bolumler():
    t = lambda *a: [c for d, s in a for c in oku(os.path.join(UD, f"{d}-{s}.conllu"))]
    uc = ("boun", "kenet", "imst")
    B = {"dev": t(*[(d, "dev") for d in uc]), "test": t(*[(d, "test") for d in uc]), "dis": t(("pud", "test"), ("gb", "test"))}
    duz = lambda m: re.sub(r"\W+", "", kucuk(m))
    yasak = {duz(c.metin) for b in B.values() for c in b}
    gor, E = set(), []
    for c in [c for y in sorted(glob.glob(os.path.join(UD, "*-train.conllu"))) for c in oku(y)]:
        d = duz(c.metin)
        if d in yasak or (d, c.derlem) in gor:
            continue
        gor.add((d, c.derlem)); E.append(c)
    B["egitim"] = E
    return B


A = None
def _kur():
    global A
    logging.disable(50); import zeyrek; A = zeyrek.MorphAnalyzer()
def _coz(w):
    s = set()
    try:
        for p in A._parse(w):
            y = [(m[0] if isinstance(m[0], str) else getattr(m[0], "id_", str(m[0])), m[1]) for m in p.morphemes]
            if kucuk("".join(x[1] for x in y)) == w:
                s.add(tuple(y))
    except Exception:
        pass
    return w, sorted(s)


def zeyrek_coz(kelimeler, yol=os.path.join(BURASI, "zeyrek.pkl")):
    D = pickle.load(open(yol, "rb")) if os.path.exists(yol) else {}
    yeni = sorted({kucuk(w) for w in kelimeler} - D.keys())
    if yeni:
        t = time.time()
        with Pool(8, _kur) as p:
            D.update(p.imap_unordered(_coz, yeni, chunksize=200))
        pickle.dump(D, open(yol, "wb")); print(len(yeni), "kelime zeyrek ile çözüldü", round(time.time() - t), "sn", flush=True)
    return D


if __name__ == "__main__":
    B = bolumler()
    for b, C in B.items():
        K = [k for c in C for k in c.kelimeler]
        print(b, len(C), "cümle", len(K), "kelime", "| 4+ harf", sum(len(k.metin) >= 4 for k in K), "| ekli", sum(len(k.metin) >= 4 and len(k.metin) > k.kok for k in K), collections.Counter(c.derlem for c in C))
    D = zeyrek_coz([k.metin for C in B.values() for c in C for k in c.kelimeler])
    print(len(D), "farklı;", sum(not v for v in D.values()), "çözülemeyen"); print(D["tarihi"], D["görevlileriyle"])
    pickle.dump({b: [(c.metin, [tuple(k) for k in c.kelimeler], c.derlem) for c in C] for b, C in B.items()}, open("bolumler.pkl", "wb"))
