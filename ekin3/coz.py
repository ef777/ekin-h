"""Düz metin -> kelimeler, cümleler, kök, ekler, sözlük hâli, tür, ek etiketleri, cümle ögeleri, düzeltilmiş yazım.

    from ekin3 import Ekin3
    e = Ekin3.yukle("ekin3.safetensors")
    for cumle in e("Kitabını evlerinden getirdiler."):
        for k in cumle: print(k.form, k.parcalar, k.lemma, k.tur, k.etiket)
    print(e.conllu("Kitabını evlerinden getirdiler."))
"""
import collections
import re
import numpy as np
import torch
from .ag import DERLEM, ONEK, SIL, TERS, yukle
from .veri import girdi, kucuk, maskeler

Kelime = collections.namedtuple("Kelime", "bas son form parcalar lemma tur etiket bas_no bag ikinci duzgun ad", defaults=("O",))
Ikinci = collections.namedtuple("Ikinci", "form lemma tur etiket bag")
PENCERE, PAY = 448, 64


def agac(P):
    """P: [n, n + 1] baş puanları (log olasılık; 0. sütun = kök) -> geçerli ağaç: tek kök, çevrimsiz (Chu-Liu/Edmonds)"""
    n = len(P)
    b = P.argmax(1)                                                   # açgözlü seçim geçerli ağaçsa en iyisi odur
    if (b == 0).sum() == 1:
        gor = np.zeros(n + 1, np.int8)
        gor[0] = 2
        for i in range(1, n + 1):
            yol, j = [], i
            while gor[j] == 0:
                gor[j] = 1
                yol.append(j)
                j = b[j - 1]
            if gor[j] == 1:
                break
            gor[yol] = 2
        else:
            return b
    S = np.full((n + 1, n + 1), -np.inf)                              # S[baş, alt]
    S[:, 1:] = P.T
    np.fill_diagonal(S, -np.inf)

    def cle(S):
        m = len(S)
        bas = np.concatenate([[-1], S[:, 1:].argmax(0)])
        renk = [0] * m
        for i in range(1, m):
            yol, j = [], i
            while j > 0 and renk[j] == 0:
                renk[j] = i
                yol.append(j)
                j = bas[j]
            if j > 0 and renk[j] == i and j in yol:
                cev = yol[yol.index(j):]
                break
        else:
            return bas
        cs, dis = set(cev), [x for x in range(m) if x not in set(cev)]
        top, c = sum(S[bas[x], x] for x in cev), len(dis)
        Y, giris, cikis = np.full((c + 1, c + 1), -np.inf), {}, {}
        for a, x in enumerate(dis):
            for b, y in enumerate(dis):
                Y[a, b] = S[x, y]
            v = [S[x, y] - S[bas[y], y] + top for y in cev]
            Y[a, c], giris[a] = max(v), cev[int(np.argmax(v))]
            v = [S[y, x] for y in cev]
            Y[c, a], cikis[a] = max(v), cev[int(np.argmax(v))]
        Y[:, 0] = -np.inf
        alt = cle(Y)
        son = bas.copy()
        for b, x in enumerate(dis):
            if b:
                son[x] = cikis[b] if alt[b] == c else dis[alt[b]]
        y = giris[alt[c]]
        son[y] = dis[alt[c]]
        return son

    en, sec = -np.inf, None
    adaylar = np.argsort(-S[0, 1:])[:3] + 1                            # tek kök: en olası üç kök denenir
    for k in adaylar:
        T = S.copy()
        T[0, 1:] = -np.inf
        T[0, k] = S[0, k]
        T[1:, k] = -np.inf
        b = cle(T)
        v = sum(T[b[i], i] for i in range(1, n + 1))
        if sec is None or v > en:
            en, sec = v, b
    return sec[1:]


def adlar(e, F):
    """Sınıf numaraları ve kelimeler -> B-/I- etiketleri; başı olmayan I- etiketi B- sayılır, hiç büyük harf içermeyen öbek ad sayılmaz"""
    R, o = [], 0
    for x in map(int, e):
        t = (x + 1) // 2
        R.append("O" if not x else ("I-" if x % 2 == 0 and o == t else "B-") + ("PER", "ORG", "LOC")[t - 1])
        o = t
    i = 0
    while i < len(R):
        j = i + 1
        while j < len(R) and R[j][0] == "I":
            j += 1
        if R[i] != "O" and not any(f[0].isupper() for f in F[i:j]):
            R[i:j] = ["O"] * (j - i)
        i = j
    return R


class Ekin3:
    def __init__(s, ag, cihaz, kokler=None, uslup="boun", ozel=None, buyuk=None):
        s.buyuk, s.pay, s.esik = buyuk, .6, .5                        # büyük boy: BERT'li kelime katmanı ve karardaki payı; cümle sonu eşiği
        s.ozel = ozel                                                 # özel ad katmanı (ozel.py); yoksa Kelime.ad hep "O"
        s.ag, s.cihaz, s.kokler, s.uslup = ag, cihaz, kokler, uslup
        s.ad = list(ag.siniflar)
        s.kesim = np.cumsum([0] + ag.boyut)

    @classmethod
    def yukle(cls, yol=None, cihaz="oto", kokler="paket", uslup="boun", ozel=None, buyuk=None):
        """yol: model dosyası ya da "ekin3a" (varsayılan) / "ekin3h" (hızlı); adla verilince ilk kullanımda indirilir (~/.cache/ekin3).
        cihaz: oto (cuda > xpu > mps > cpu) | cpu | cuda | xpu
        kokler: "paket" = paketteki kök ve kelime listeleri (yazım düzeltme bunlarla yapılır); None = kullanma
        buyuk: buyuk.pt yolu; tür, etiket ve cümle ögelerinde BERT tabanlı ikinci görüş
        ozel: ozel.pt yolu; verilirse kişi, yer, kurum adları da bulunur"""
        import os
        from .indir import cihaz_sec, indir
        cihaz = cihaz_sec(cihaz)
        yol = yol or "ekin3a"
        if yol in ("ekin3a", "ekin3h"):                                     # adla verilirse GitHub sürümünden indirilir
            yol = indir(yol + ".safetensors")
        if kokler == "paket":
            from .kokler import Kokler
            burasi = os.path.dirname(os.path.abspath(__file__))
            kokler = Kokler(burasi) if os.path.exists(os.path.join(burasi, "kokler.tsv")) else None
        ag = yukle(yol, cihaz)
        if ozel:
            from .ozel import ozel_yukle
            ozel = ozel_yukle(ozel, ag.d, cihaz)
        if buyuk:
            from .buyuk import Buyuk
            buyuk = Buyuk(buyuk, ag, cihaz)
        return cls(ag, cihaz, kokler, uslup, ozel, buyuk)

    def _oto(s):
        return torch.autocast(s.cihaz.split(":")[0], dtype=torch.bfloat16, enabled=s.cihaz != "cpu")

    # -------------------------------------------------------------- 1. geçiş: kelime ve cümle sınırları
    @torch.no_grad()
    def bol(s, metin, parti=8, sakla=None, uslup=None):
        """-> [[(bas, son), ...] her cümle için]. Uzun metin örtüşen pencerelerle okunur. sakla: verilen listeye gövde çıktıları eklenir (hızlı kip)"""
        P, C = [], []
        for m in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", metin):           # paragraflar
            a, z = m.span()
            C.append((a, z))
            while True:
                b = min(a + PENCERE, z)
                P.append((a, b, a if a == m.start() else a + PAY, z if b == z else b - PAY))
                if b == z:
                    break
                a = b - 2 * PAY
        bas, cson = np.zeros(len(metin) + 1), np.zeros(len(metin) + 1)
        sira = sorted(range(len(P)), key=lambda i: P[i][1] - P[i][0])
        for q in range(0, len(sira), parti):
            I = [P[i] for i in sira[q:q + parti]]
            X, D = girdi([metin[a:b].replace("\n", " ") for a, b, _, _ in I], [DERLEM.index(uslup or s.uslup)] * len(I))
            with s._oto():
                govde, o = s.ag.harfler(torch.from_numpy(X).to(s.cihaz), torch.from_numpy(D).to(s.cihaz))
            if sakla is not None:
                sakla += [(a, b, govde[j], {k: v[j] for k, v in o.items()}) for j, (a, b, _, _) in enumerate(I)]
            o = o["bolme"].float().sigmoid().cpu().numpy()
            for (a, b, x, y), v in zip(I, o):
                bas[x:y], cson[x:y] = v[ONEK + x - a:ONEK + y - a, 0], v[ONEK + x - a:ONEK + y - a, 1]
        cumleler = []
        for a, z in C:
            T, i = [], a
            for m in re.finditer(r"\S+", metin[a:z]):
                i, j = a + m.start(), a + m.end()
                k = [i] + [u for u in range(i + 1, j) if bas[u] > .5] + [j]
                T += list(zip(k, k[1:]))
            if not T:
                continue
            S, cum = [], []
            for t in T:
                cum.append(t)
                if cson[t[1] - 1] > s.esik:
                    S.append(cum)
                    cum = []
            S += [cum] if cum else []
            cumleler += S
        return cumleler

    # -------------------------------------------------------------- 2. geçiş: çözümleme
    @torch.no_grad()
    def coz(s, metin, cumleler, parti=8, uslup=None, sakli=None):
        """cümleler: bol() çıktısı -> [[Kelime, ...], ...]. sakli: bol()'un sakladığı gövde çıktıları; içinde bütünüyle geçen cümle yeniden okunmaz"""
        D0, R = DERLEM.index(uslup or s.uslup), [None] * len(cumleler)
        par = []
        for i, c in enumerate(cumleler):                              # çok uzun cümle parça parça çözülür
            q = []
            for t in c:
                if q and t[1] - q[0][0] > PENCERE:
                    par.append((i, q))
                    q = []
                q.append((t[0], min(t[1], t[0] + PENCERE)))
            par.append((i, q))
        sira, Y, hazir = sorted(range(len(par)), key=lambda i: par[i][1][-1][1] - par[i][1][0][0]), [None] * len(par), {}
        if sakli:
            sakli = sorted(sakli, key=lambda t: t[0])
            for i, (_, q) in enumerate(par):
                u = [t for t in sakli if t[0] <= q[0][0] and q[-1][1] <= t[1]]
                if u:                                                 # cümlenin iki yanında en çok bağlam bırakan pencere
                    hazir[i] = max(u, key=lambda t: min(q[0][0] - t[0] if t[0] else PAY, t[1] - q[-1][1] if t[1] < len(metin) else PAY))
            sira.sort(key=lambda i: i in hazir)                       # sıralama kararlı: iki küme de kendi içinde uzunluğa göre kalır
        ayir = len(sira) - len(hazir)
        for I in [sira[q:min(q + parti, ayir)] for q in range(0, ayir, parti)] + [sira[q:q + parti] for q in range(ayir, len(sira), parti)]:
            M = [metin[par[i][1][0][0]:par[i][1][-1][1]] for i in I]
            YER = [[(a - par[i][1][0][0], z - par[i][1][0][0]) for a, z in par[i][1]] for i in I]
            X, D = girdi([m.replace("\n", " ") for m in M], [D0] * len(I))
            K, AY = (torch.from_numpy(v).to(s.cihaz) for v in maskeler(YER, [[len(y)] for y in YER], X.shape[1]))
            with s._oto():
                if I[0] in hazir:
                    h, o = s._dilim([(hazir[i], par[i][1][0][0], par[i][1][-1][1]) for i in I], X.shape[1])
                else:
                    h, o = s.ag.harfler(torch.from_numpy(X).to(s.cihaz), torch.from_numpy(D).to(s.cihaz))
                sin, bp, ara = s.ag.kelimeler(h, K, AY)
                oz = s.ozel(s.ag, h, K).argmax(-1).cpu().numpy() if s.ozel else None
            kok, ek = o["kok"].cpu().numpy(), o["ek"].sigmoid().cpu().numpy()
            H = {k: o[k].log_softmax(-1).cpu().numpy() for k in ("lemma", "ekle", "yaz", "yaz_ekle")}
            bp = bp.log_softmax(-1)
            if s.buyuk:
                KEL = [[s._bicim(m[a:z], s._duz(m[a:z], {k: v[j] for k, v in H.items()}, ONEK + a)) for a, z in y] for j, (m, y) in enumerate(zip(M, YER))]
                sin2, bp2, ara2 = s.buyuk.kelimeler(KEL, D0, K.shape[1])
                sin = torch.cat([(1 - s.pay) * x.log_softmax(-1) + s.pay * y.log_softmax(-1) for x, y in zip(sin.float().split(s.ag.boyut, -1), sin2.split(s.ag.boyut, -1))], -1)
                bp = (1 - s.pay) * bp + s.pay * bp2.log_softmax(-1)
            bp = bp.float().cpu().numpy()
            BAS, baslar = np.zeros(bp.shape, np.float32), []
            for j, y in enumerate(YER):
                b = agac(bp[j, :len(y), :len(y) + 1].astype(np.float64))
                baslar.append(b)
                BAS[j, range(len(y)), b] = 1
            B = torch.from_numpy(BAS).to(s.cihaz)
            bag = s.ag.bag(ara, B)
            if s.buyuk:
                bag = (1 - s.pay) * bag.log_softmax(-1) + s.pay * s.buyuk.m.bag(ara2, B).log_softmax(-1)
            kokte = s.ag.baglar.index("root")
            bag[..., kokte] -= 1e4 * (1 - torch.from_numpy(BAS[..., 0]).to(s.cihaz))
            bag[..., kokte] += 1e4 * torch.from_numpy(BAS[..., 0]).to(s.cihaz)
            bag = bag.argmax(-1).cpu().numpy()
            sin = np.stack([x.argmax(-1).cpu().numpy() for x in sin.split(s.ag.boyut, -1)], -1)
            for j, i in enumerate(I):
                Y[i] = [s._kelime(M[j], a, z, par[i][1][0][0], kok[j], ek[j], {k: v[j] for k, v in H.items()}, sin[j, w], int(baslar[j][w]), s.ag.baglar[bag[j, w]])
                        for w, (a, z) in enumerate(YER[j])]
                if oz is not None:
                    Y[i] = [t._replace(ad=x) for t, x in zip(Y[i], adlar(oz[j, :len(Y[i])], [t.form for t in Y[i]]))]
        for (i, _), y in zip(par, Y):
            if R[i] is None:
                R[i] = y
            else:                                                     # bölünmüş uzun cümle: ikinci parçanın kökü ilkine bağlanır
                n, k = len(R[i]), next(u for u, t in enumerate(R[i]) if t.bas_no == 0) + 1
                R[i] += [t._replace(bas_no=t.bas_no + n) if t.bas_no else t._replace(bas_no=k, bag="parataxis") for t in y]
        return R

    def _dilim(s, L, boy):
        """Saklı gövde çıktılarından cümle dilimleri; konumlar _kelime'nin beklediği düzende (ONEK harf sonra başlar)"""
        al = lambda t, a, b: torch.nn.functional.pad(t[a:b], (0, 0) * (t.dim() - 1) + (0, boy - (b - a)))
        yer = [(p[2], p[3], a - p[0], ONEK + z - p[0]) for p, a, z in L]
        return torch.stack([al(h, a, z) for h, _, a, z in yer]), {k: torch.stack([al(o[k], a, z) for _, o, a, z in yer]) for k in L[0][0][3]}

    def _yaz(s, kel, H1, H2, o):
        h1, h2 = H1[o:o + len(kel), 1:].argmax(-1) + 1, H2[o:o + len(kel)].argmax(-1)
        return "".join(("" if a == SIL else TERS.get(int(a), w)) + (TERS.get(int(b), "") if b else "") for w, a, b in zip(kel, h1, h2))

    def _duz(s, form, H, o):
        """düzeltilmiş yazım, küçük harfle"""
        kel = kucuk(form)
        if not any(h.isalpha() for h in form):
            return kel
        duz = s._yaz(kel, H["yaz"], H["yaz_ekle"], o) or kel
        return s.kokler.yazim(duz, H["yaz"][o:o + len(kel)], H["yaz_ekle"][o:o + len(kel)], kel) if s.kokler else duz

    @staticmethod
    def _bicim(form, y):
        """düzeltilmiş yazıma kelimenin büyük harfini geri verir"""
        if y == kucuk(form):
            return form
        return {"i": "İ", "ı": "I"}.get(y[0], y[0].upper()) + y[1:] if form[0] != kucuk(form[0]) else y

    def _kelime(s, metin, a, z, kayma, kok, ek, H, sin, bas_no, bag):
        o, form = ONEK + a, metin[a:z]
        ad = [{k: s.ag.siniflar[k][c] for k, c in zip(s.ad, sin[y])} for y in range(2)]
        et = ["|".join(f"{k}={v}" for k, v in sorted(y.items(), key=lambda t: t[0].lower()) if v != "_" and k not in ("tur", "ikinci")) or "_" for y in ad]
        harfli = any(h.isalpha() for h in form)
        ikinci, uz = None, len(form)
        if harfli and ad[0]["ikinci"] != "_":
            n, l2, b2 = ad[0]["ikinci"].split(" ")
            if 0 < int(n) < len(form):
                uz -= int(n)
                ikinci = Ikinci(form[uz:], l2, ad[1]["tur"], et[1], b2)
        if not harfli or ad[0]["tur"] in ("PUNCT", "NUM", "SYM"):
            return Kelime(a + kayma, z + kayma, form, [form], kucuk(form), ad[0]["tur"], et[0], bas_no, bag, ikinci, form)
        kes = next((u for u, h in enumerate(form) if h in "'’" and u), None)       # Ankara'dan: kök kesmede biter
        k = min(kes or 1 + int(kok[o + 1:o + uz + 1].argmax()), uz)
        kel = kucuk(form)
        lemma = s._yaz(kel[:k], H["lemma"], H["ekle"], o) or kel[:k]
        duz = s._duz(form, H, o)
        if s.kokler:
            lemma = s.kokler.duzelt(lemma, H["lemma"][o:o + k], H["ekle"][o:o + k])
        sinir = [k] + [u for u in range(k + 1, len(form)) if ek[o + u] > .5 and u - 1 != kes] + [len(form)]
        parca = [form[:k]] + [form[x:y] for x, y in zip(sinir, sinir[1:]) if y > x]
        if ad[0]["tur"] == "PROPN" and form[0] != kel[0]:
            lemma = {"i": "İ", "ı": "I"}.get(lemma[0], lemma[0].upper()) + lemma[1:]
        return Kelime(a + kayma, z + kayma, form, parca, lemma, ad[0]["tur"], et[0], bas_no, bag, ikinci, duz)

    # -------------------------------------------------------------- kullanım
    def __call__(s, metin, parti=8, uslup=None, hizli=False):
        """hizli: metin bir kez okunur; CPU'da yaklaşık bir buçuk kat hızlı, doğruluk farkı README'de"""
        sakla = [] if hizli else None
        return s.coz(metin, s.bol(metin, parti, sakla, uslup), parti, uslup, sakla)

    def conllu(s, metin, cumleler=None, **k):
        """Stanza ve UDPipe ile aynı çıktı biçimi"""
        Y = []
        for n, c in enumerate(cumleler if cumleler is not None else s(metin, **k), 1):
            no, i = [], 0                                             # belirteç -> sözcük numarası
            for t in c:
                no.append(i + 1)
                i += 2 if t.ikinci else 1
            Y += [f"# sent_id = {n}", "# text = " + metin[c[0].bas:c[-1].son].replace("\n", " ")]
            for j, t in enumerate(c):
                ara = "|".join((["NER=" + t.ad] if t.ad != "O" else []) + (["SpaceAfter=No"] if j + 1 < len(c) and c[j + 1].bas <= t.son else [])) or "_"
                bas, u = no[t.bas_no - 1] if t.bas_no else 0, t.ikinci
                if u:
                    Y.append(f"{no[j]}-{no[j] + 1}\t{t.form}" + "\t_" * 7 + f"\t{ara}")
                    Y.append("\t".join([str(no[j]), t.form[:-len(u.form)], t.lemma, t.tur, "_", t.etiket, str(bas), t.bag, "_", "_"]))
                    Y.append("\t".join([str(no[j] + 1), u.form, u.lemma, u.tur, "_", u.etiket, str(no[j]), u.bag, "_", "_"]))
                else:
                    Y.append("\t".join([str(no[j]), t.form, t.lemma, t.tur, "_", t.etiket, str(bas), t.bag, "_", ara]))
            Y.append("")
        return "\n".join(Y) + "\n"

    def sozluk(s, metin, **k):
        """JSON'a hazır çıktı: cümle başına kelime sözlükleri"""
        R = []
        for c in s(metin, **k):
            R.append([{"form": t.form, "bas": t.bas, "son": t.son, "parcalar": t.parcalar, "lemma": t.lemma, "tur": t.tur, "etiket": t.etiket,
                       "bas_no": t.bas_no, "bag": t.bag, "duzgun": t.form if t.duzgun == t.form else s._bicim(t.form, t.duzgun), "ad": t.ad,
                       "ikinci": t.ikinci._asdict() if t.ikinci else None} for t in c])
        return R

    def duzelt(s, metin, **k):
        """Yazım düzeltme; büyük harf ve noktalama korunur"""
        P, son = [], 0
        for c in s(metin, **k):
            for t in c:
                P += [metin[son:t.bas], t.form if t.duzgun == t.form else s._bicim(t.form, t.duzgun)]
                son = t.son
        return "".join(P) + metin[son:]
