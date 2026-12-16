"""EKİN-2: Türkçe kelimeleri cümlenin tamamına bakarak köke ve eklere ayırır. Sözlük kullanmaz.

    from ekin2.bolucu import Bolucu2
    b = Bolucu2.yukle("ekin2_bolucu.safetensors")
    b.bol("Kitaplarımızı okudular.")     # [('Kitap', ['lar', 'ımız', 'ı']), ('oku', ['du', 'lar'])]
"""
import json, re, sys
import numpy as np, torch
try:
    from . import model as M                                                     # paket olarak
except ImportError:
    import model as M                                                           # python ekin2/bolucu.py ...

HARF = "A-Za-zÇĞİÖŞÜçğıöşüâîûÂÎÛ"
KELIME = re.compile(f"[{HARF}]+(?:['’][{HARF}]+)?")
ONEK, EN_UZUN = 2, 480


class Ag(torch.nn.Module):
    """Gövde + derlem gömmesi (0 = bilinmiyor; kullanımda hep 0)."""
    def __init__(s, d, n, derlem=8):
        super().__init__()
        s.g = M.Ekin2(d, n, d // 64)
        s.derlem = torch.nn.Embedding(derlem, d)
        s.son = torch.nn.Parameter(torch.zeros(1))

    def forward(s, X):
        g, L = s.g, X.shape[1]
        hd = g.ayar["d"] // g.ayar["h"]
        f = torch.outer(torch.arange(L, device=X.device).float(), 10000.0 ** (-torch.arange(0, hd, 2, device=X.device).float() / hd))
        h = g.gom(X) + s.derlem.weight[0]
        m = (X == M.DOLGU)[:, None, None, :]
        for b in g.blok:
            h = b(h, (f.cos(), f.sin()), m)
        return g.sinir(g.son(h))


class Bolucu2:
    def __init__(s, ag, cihaz):
        s.ag, s.cihaz = ag.to(cihaz).eval(), cihaz

    @classmethod
    def yukle(cls, yol, cihaz="cpu"):
        from safetensors import safe_open
        with safe_open(yol, "pt") as f:
            a = json.loads(f.metadata()["ayar"])
            w = {k: f.get_tensor(k).float() for k in f.keys()}
        ag = Ag(a["d"], a["n"])
        ag.load_state_dict(w)
        return cls(ag, cihaz)

    @staticmethod
    def _parcala(metin):
        """Uzun metni satır ve cümle sonlarından, olmazsa boşluktan en çok EN_UZUN harflik parçalara ayırır -> (bas, son)"""
        P = []
        for m in re.finditer(r"[^\n]+", metin):
            a, z = m.span()
            while z - a > EN_UZUN:
                k = max([x.end() for x in re.finditer(r"[.!?…]\s+", metin[a:a + EN_UZUN])] or [0]) or metin.rfind(" ", a, a + EN_UZUN) + 1 - a
                k = k if k > 0 else EN_UZUN
                P.append((a, a + k))
                a += k
            P.append((a, z))
        return P

    @torch.no_grad()
    def sinirlar(s, metin, parti=32, esik=0.5):
        """-> [(kelime başı, kelime sonu, kökün bittiği yer, [öteki ek sınırları])], yerler harf konumu"""
        P = [(a, z, [(m.start() + a, m.end() + a) for m in KELIME.finditer(metin[a:z])]) for a, z in s._parcala(metin)]
        P = [p for p in P if p[2]]
        cikti = {}
        sira = sorted(range(len(P)), key=lambda i: P[i][1] - P[i][0])
        for q in range(0, len(sira), parti):
            I = sira[q:q + parti]
            L = (max(P[i][1] - P[i][0] for i in I) + ONEK + 16) // 16 * 16
            X = np.zeros((len(I), L), np.int64)
            X[:, 0], X[:, 1] = M.BILINMEYEN, M.SOZLUK[" "]
            for j, i in enumerate(I):
                a, z, _ = P[i]
                X[j, ONEK:ONEK + z - a] = M.kodla(metin[a:z])
                X[j, ONEK + z - a] = M.SOZLUK["\n"]
            with torch.autocast(s.cihaz.split(":")[0], dtype=torch.bfloat16, enabled=s.cihaz != "cpu"):
                kok, ek = s.ag(torch.from_numpy(X).to(s.cihaz))
            kok, ek = kok.float().cpu().numpy(), ek.float().sigmoid().cpu().numpy()
            for j, i in enumerate(I):
                a, _, W = P[i]
                y = []
                for b, e in W:
                    t = next((u for u in range(b, e) if metin[u] in "'’"), None)      # Ankara'dan: kök kesme işaretinde biter
                    o = ONEK - a
                    k = t if t is not None else b + 1 + int(kok[j, b + o + 1:e + o + 1].argmax())
                    y.append((b, e, k, [u for u in range(k + 1, e) if ek[j, u + o] > esik and u - 1 != t]))
                cikti[i] = y
        return [w for i in range(len(P)) for w in cikti[i]]

    def bol(s, metin):
        """-> [(kök, [ek, ...]), ...]"""
        R = []
        for b, e, k, E in s.sinirlar(metin):
            n = [k] + E + [e]
            R.append((metin[b:k], [metin[x:y] for x, y in zip(n, n[1:]) if y > x]))
        return R


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Metni kök ve eklerine ayırır")
    ap.add_argument("metin", nargs="*")
    ap.add_argument("--agirlik", default="ekin2_bolucu.safetensors")
    ap.add_argument("--cihaz", default="cpu", help="cpu, cuda veya xpu")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8"); sys.stdin.reconfigure(encoding="utf-8")
    b = Bolucu2.yukle(a.agirlik, a.cihaz)
    for t in a.metin or (x.rstrip("\n") for x in sys.stdin):
        r = b.bol(t)
        print(json.dumps(r, ensure_ascii=False) if a.json else "  ".join("|".join([k] + e) for k, e in r))
