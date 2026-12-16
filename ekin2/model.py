"""EKİN-2: cümlenin tamamını (iki yöne) gören harf düzeyinde kök/ek bölücü."""
import torch, torch.nn as nn, torch.nn.functional as F
HARFLER = "abcçdefgğhıijklmnoöprsştuüvyzqwxâîûABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWXÂÎÛ0123456789 \n.,;:!?'\"-()/%&*+=@#_[]’‘“”…–—"
DOLGU, BILINMEYEN, MASKE = 0, 1, 2
SOZLUK = {h: i + 3 for i, h in enumerate(dict.fromkeys(HARFLER))}
V = len(SOZLUK) + 3


class Norm(nn.Module):
    def __init__(self, d): super().__init__(); self.w = nn.Parameter(torch.ones(d))
    def forward(self, x): y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.w


class Blok(nn.Module):
    def __init__(self, d, h, birak):
        super().__init__(); self.h = h; m = int(d * 8 / 3) // 16 * 16
        self.n1, self.n2, self.n3 = Norm(d), Norm(d), Norm(d); self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False); self.qn, self.kn = Norm(d // h), Norm(d // h)
        self.kv = nn.Conv1d(d, d, 7, padding=3, groups=d); self.ko = nn.Linear(d, d, bias=False)
        self.w1, self.w3, self.w2 = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False); self.birak = nn.Dropout(birak)
    def forward(self, x, cs, maske):
        B, L, d = x.shape; y = self.n3(x); x = x + self.ko(F.silu(self.kv(y.transpose(1, 2)).transpose(1, 2)))          # yerel: komşu harfler
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4); q, k = self.qn(q), self.kn(k); c, s = cs
        def don(t): a, b = t.float().chunk(2, -1); return torch.cat([a * c - b * s, a * s + b * c], -1).to(x.dtype)
        a = (don(q) @ don(k).transpose(-1, -2)).float() * (d // self.h) ** -0.5                                              # A770: SDPA geri yönü NaN -> elle
        a = a.masked_fill(maske, -1e4).softmax(-1).to(v.dtype); x = x + self.birak(self.o((a @ v).transpose(1, 2).reshape(B, L, d)))
        y = self.n2(x); return x + self.birak(self.w2(F.silu(self.w1(y)) * self.w3(y)))


class Ekin2(nn.Module):
    def __init__(self, d=384, n=8, h=6, birak=0.0):
        super().__init__(); self.ayar = dict(d=d, n=n, h=h); self.gom = nn.Embedding(V, d); self.blok = nn.ModuleList([Blok(d, h, birak) for _ in range(n)]); self.son = Norm(d)
        self.harf = nn.Linear(d, V); self.kok = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1)); self.ek = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
        for b in self.blok:
            for w in (b.o, b.w2, b.ko): nn.init.zeros_(w.weight)
        nn.init.normal_(self.gom.weight, std=0.02 * 10)
    def govde(self, x):
        L = x.shape[1]; hd = self.ayar["d"] // self.ayar["h"]; f = torch.outer(torch.arange(L, device=x.device).float(), 10000.0 ** (-torch.arange(0, hd, 2, device=x.device).float() / hd)); cs = f.cos(), f.sin()
        h = self.gom(x); m = (x == DOLGU)[:, None, None, :]
        for b in self.blok: h = b(h, cs, m)
        return self.son(h)
    def sinir(self, h):
        """i. çıktı: i-1 ile i. harf arası. -> kök sonu puanı, ek sınırı logiti"""
        c = torch.cat([F.pad(h, (0, 0, 1, 0))[:, :-1], h], -1); return self.kok(c)[..., 0].float(), self.ek(c)[..., 0].float()


def kodla(m): return [SOZLUK.get(h, BILINMEYEN) for h in m]
