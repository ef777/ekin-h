"""EKİN bölücü: 205M'lik modelin yalnız metni parçalayan kısmı. Dil modeli olmadan tek başına çalışır.

    from ekin.bolucu import Bolucu
    b = Bolucu.yukle("ekin_bolucu.safetensors")
    b.bol("Evlerimizden çıktık.")        # [['Evlerimiz', 'den'], [' çık', 'tık'], ['.']]
"""
import json
import os
import torch
import torch.nn as nn

os.environ.setdefault("EKIN_TORCH_GDN", "1")      # saf PyTorch çekirdeği: derleyici ve Triton gerekmez
from .model import Blok, GDNKaristirici, RMSNorm, Yonlendirici


class _Kat(nn.Module):
    def __init__(self, d, n_kod, n_bas):
        super().__init__()
        self.kod = nn.ModuleList([Blok(d, GDNKaristirici(d, n_bas)) for _ in range(n_kod)])
        self.kod_son = RMSNorm(d)
        self.yon = Yonlendirici(d)

    def forward(self, x, izin=None):
        for k in self.kod:
            x = k(x)
        h = self.kod_son(x)
        return h, self.yon(h, izin)[1]


class Bolucu(nn.Module):
    def __init__(self, d, n_kod, n_bas):
        super().__init__()
        self.gom = nn.Embedding(256, d[0])
        self.k1 = _Kat(d[0], n_kod[0], n_bas[0])
        self.icer = nn.Linear(d[0], d[1], bias=False)
        self.k2 = _Kat(d[1], n_kod[1], n_bas[1])

    @staticmethod
    def modelden(ck):
        """Tam EKİN-H checkpoint'inden bölücüyü ayırır."""
        a = ck.get("ayar") or ck["d"]["ayar"]
        b = Bolucu(a["d"][:2], a["n_kod"], a["n_bas"][:2])
        ad = {"gom.": "gom.", "govde.icer.": "icer."}
        for p in ("kod.", "kod_son.", "yon."):
            ad["govde." + p] = "k1." + p; ad["govde.ic." + p] = "k2." + p
        w = {y + k[len(e):]: v for k, v in ck["model"].items() for e, y in ad.items() if k.startswith(e)}
        b.load_state_dict(w)
        return b.eval(), {"d": list(a["d"][:2]), "n_kod": list(a["n_kod"]), "n_bas": list(a["n_bas"][:2])}

    @staticmethod
    def yukle(yol, cihaz="cpu"):
        from safetensors import safe_open
        with safe_open(yol, "pt") as f:
            a = json.loads(f.metadata()["ayar"]); w = {k: f.get_tensor(k) for k in f.keys()}
        b = Bolucu(a["d"], a["n_kod"], a["n_bas"]); b.load_state_dict(w)
        return b.to(cihaz).eval()

    @torch.no_grad()
    def forward(self, x):
        """x: [B,L] bayt -> (ek sınırı [B,L], kelime sınırı [B,L])"""
        izin = (x & 0xC0) != 0x80                         # harfi ortadan bölme
        izin[:, 0] = True
        h, b1 = self.k1(self.gom(x), izin)
        M = min(max(2, int(b1.sum(1).max())), b1.shape[1])         # yönlendirici en az 2 konum ister
        sira = torch.argsort((~b1).to(torch.int8), dim=1, stable=True)[:, :M]
        _, b = self.k2(self.icer(torch.gather(h, 1, sira[..., None].expand(-1, -1, h.shape[-1]))))
        b &= torch.arange(M, device=x.device)[None] < b1.sum(1, keepdim=True)
        return b1, torch.zeros_like(b1).scatter(1, sira, b)

    def sinirlar(self, metinler):
        """Her metin için karakter konumları: [(ek sınırları, kelime sınırları)]. Metinler sağdan doldurulur (model nedensel)."""
        B = [m.encode() for m in metinler]; L = max(2, max(map(len, B)))
        c = self.gom.weight.device
        b1, b2 = (t.cpu() for t in self(torch.tensor([list(b) + [0] * (L - len(b)) for b in B], device=c)))
        S = []
        for i, (m, b) in enumerate(zip(metinler, B)):
            kar = {}; k = 0
            for j, ch in enumerate(m):
                kar[k] = j; k += len(ch.encode())
            S.append(tuple({kar[p] for p in torch.nonzero(t[i, :len(b)]).flatten().tolist()} for t in (b1, b2)))
        return S

    def bol(self, metin):
        if not metin:
            return []
        s1, s2 = self.sinirlar([metin])[0]
        u = sorted(s1) + [len(metin)]; R = []
        for a, b in zip(u, u[1:]):
            if a in s2 or not R:
                R.append([])
            R[-1].append(metin[a:b])
        return R
