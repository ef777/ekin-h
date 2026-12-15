"""EKİN-H: tokenizer'sız hiyerarşik Türkçe dil modeli + kontrol Transformer'ı.

Bileşenler: Gated DeltaNet, kapılı attention (QK-norm), mHC (çok akışlı artık), H-Net dinamik bölütleme,
EMA geri-açma + STE güven, oran kaybı, MTP başlığı.
"""
import math
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .gdn import gdn

CKPT = {"acik": False}   # aktivasyon checkpoint (bellek <-> ~%30 ek hesap)


def _ck(fn, *args):
    if CKPT["acik"] and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


# ----------------------------------------------------------------------------- temel parçalar
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps
        self.ters_d = 1.0 / d

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) * self.ters_d + self.eps)).to(x.dtype) * self.w


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class KisaKonv(nn.Module):
    """Nedensel derinlemesine 1B konvolüsyon (GDN'nin kısa konvolüsyonu)."""
    def __init__(self, d, k=4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, k, groups=d, bias=False)

    def forward(self, x):
        x = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return F.silu(self.conv(x)).transpose(1, 2)


def _rope(L, hd, device, taban=10000.0):
    inv = 1.0 / (taban ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(L, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def _rope_uygula(x, cos, sin):  # x [B,L,H,hd]
    x1, x2 = x.float().chunk(2, -1)
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1).to(x.dtype)


# ----------------------------------------------------------------------------- karıştırıcılar
@torch.compiler.disable
def _sdpa(q, k, v):
    """Derleme dışı: XPU'nun birleşik SDPA çekirdeği (attention matrisini açmaz)."""
    if q.is_cuda:   # NVIDIA: FlashAttention çekirdeği sağlam ve hızlı
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    # A770: XPU SDPA geri yönü büyük batch'te NaN üretiyor (teshis_nan.py, 2026-12-15) -> elle fp32 attention
    L = q.shape[-2]
    s = (q.float() @ k.float().transpose(-1, -2)) * q.shape[-1] ** -0.5
    s = s.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), 1), float("-inf"))
    return (s.softmax(-1) @ v.float()).to(q.dtype)


class GDNKaristirici(nn.Module):
    def __init__(self, d, n_bas, bas_boyu=None):
        super().__init__()
        hd = bas_boyu or d // n_bas
        self.H, self.hd = n_bas, hd
        self.q = nn.Linear(d, n_bas * hd, bias=False)
        self.k = nn.Linear(d, n_bas * hd, bias=False)
        self.v = nn.Linear(d, n_bas * hd, bias=False)
        self.a = nn.Linear(d, n_bas, bias=False)
        self.b = nn.Linear(d, n_bas, bias=False)
        self.kapi = nn.Linear(d, n_bas * hd, bias=False)
        self.o = nn.Linear(n_bas * hd, d, bias=False)
        self.kq, self.kk, self.kv = KisaKonv(n_bas * hd), KisaKonv(n_bas * hd), KisaKonv(n_bas * hd)
        self.A_log = nn.Parameter(torch.log(torch.empty(n_bas).uniform_(1, 16)))
        dt = torch.exp(torch.empty(n_bas).uniform_(math.log(1e-3), math.log(0.1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus^-1
        self.onorm = RMSNorm(hd)

    def forward(self, x):
        B, L, _ = x.shape
        H, hd = self.H, self.hd
        q = F.normalize(self.kq(self.q(x)).view(B, L, H, hd).float(), dim=-1).to(x.dtype)
        k = F.normalize(self.kk(self.k(x)).view(B, L, H, hd).float(), dim=-1).to(x.dtype)
        v = self.kv(self.v(x)).view(B, L, H, hd)
        beta = torch.sigmoid(self.b(x).float())
        g = -self.A_log.float().exp() * F.softplus(self.a(x).float() + self.dt_bias)
        o = gdn(q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous())
        o = self.onorm(o) * F.silu(self.kapi(x)).view(B, L, H, hd)
        return self.o(o.reshape(B, L, H * hd))


class KapiliAttention(nn.Module):
    """Qwen3-Next tarzı: QK-RMSNorm, RoPE, sigmoid çıkış kapısı."""
    def __init__(self, d, n_bas):
        super().__init__()
        self.H, self.hd = n_bas, d // n_bas
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.kapi = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.H, self.hd).unbind(2)
        q, k = self.qn(q), self.kn(k)
        cos, sin = _rope(L, self.hd, x.device)
        q, k = _rope_uygula(q, cos, sin), _rope_uygula(k, cos, sin)
        o = _sdpa(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous())
        o = o.transpose(1, 2).reshape(B, L, d) * torch.sigmoid(self.kapi(x))
        return self.o(o)


# ----------------------------------------------------------------------------- bloklar
class Blok(nn.Module):
    """Düz ön-normlu blok (kodlayıcı/çözücü ve kontrol modeli için)."""
    def __init__(self, d, karistirici, mlp_carpan=2.0):
        super().__init__()
        self.n1, self.mix = RMSNorm(d), karistirici
        self.mlp = SwiGLU(d, int(d * mlp_carpan)) if mlp_carpan else None
        self.n2 = RMSNorm(d) if mlp_carpan else None

    def _f(self, x):
        x = x + self.mix(self.n1(x))
        if self.mlp is not None:
            x = x + self.mlp(self.n2(x))
        return x

    def forward(self, x):
        return _ck(self._f, x)


def sinkhorn(logit, adim=8):
    # Log uzayında: eski exp-sonra-böl sürümü logitler büyüyünce bir satırı tamamen 0'a düşürüp
    # 0/0 -> geri yönde NaN üretiyordu (testler/teshis_nan2.py, 2026-12-15). Matematiksel olarak aynı.
    L = logit.float()
    for _ in range(adim):
        L = L - L.logsumexp(-1, keepdim=True)
        L = L - L.logsumexp(-2, keepdim=True)
    return L.exp()


if __import__("os").environ.get("EKIN_SINK_DERLE") == "1":   # hız denemesi: Sinkhorn'u tek çekirdeğe füzyonla
    sinkhorn = torch.compile(sinkhorn, dynamic=True)


class MHCAlt(nn.Module):
    """mHC: n paralel artık akış; H_res çift-stokastik (Sinkhorn), H_pre/H_post kapılı, girdiye bağlı."""
    def __init__(self, d, n, f):
        super().__init__()
        self.n, self.f, self.norm = n, f, RMSNorm(d)
        self.pre0 = nn.Parameter(torch.full((n,), math.log(1 / (n - 1))))  # sigmoid -> 1/n
        self.post0 = nn.Parameter(torch.zeros(n))                           # 2*sigmoid -> 1
        self.res0 = nn.Parameter(torch.eye(n) * 6.0)                        # ~ birim
        self.dnorm = RMSNorm(n * d)
        self.din = nn.Linear(n * d, 2 * n + n * n, bias=False)
        nn.init.zeros_(self.din.weight)

    def forward(self, X):
        return _ck(self._f, X)

    def _f(self, X):  # [B,L,n,d]
        B, L, n, d = X.shape
        c = self.din(self.dnorm(X.reshape(B, L, n * d))).float()
        pre = torch.sigmoid(self.pre0 + c[..., :n])
        post = 2 * torch.sigmoid(self.post0 + c[..., n:2 * n])
        Hres = sinkhorn(self.res0 + c[..., 2 * n:].view(B, L, n, n))
        x = torch.einsum("bln,blnd->bld", pre.to(X.dtype), X)
        y = self.f(self.norm(x))
        return torch.einsum("blmn,blnd->blmd", Hres.to(X.dtype), X) + post.to(X.dtype)[..., None] * y[..., None, :]


class AnaAg(nn.Module):
    """Hibrit 3:1 (GDN,GDN,GDN,Attn) + mHC + SwiGLU."""
    def __init__(self, d, n_katman, n_bas, oran=4, n_akis=4, mlp_carpan=2.67):
        super().__init__()
        self.n_akis = n_akis
        alt = []
        for i in range(n_katman):
            mix = KapiliAttention(d, n_bas) if (i % oran == oran - 1) else GDNKaristirici(d, n_bas)
            alt.append(MHCAlt(d, n_akis, mix))
            alt.append(MHCAlt(d, n_akis, SwiGLU(d, int(d * mlp_carpan))))
        self.alt = nn.ModuleList(alt)
        self.son = RMSNorm(d)

    def forward(self, x, gecerli=None):
        X = x[:, :, None, :].expand(-1, -1, self.n_akis, -1).contiguous()
        for m in self.alt:
            X = m(X)
        return self.son(X.sum(2)), []


# ----------------------------------------------------------------------------- H-Net dinamik bölütleme
class Yonlendirici(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.wq.weight.copy_(torch.eye(d)); self.wk.weight.copy_(torch.eye(d))

    def forward(self, h, izin=None):
        q = F.normalize(self.wq(h).float(), dim=-1)
        k = F.normalize(self.wk(h).float(), dim=-1)
        cos = (q[:, 1:] * k[:, :-1]).sum(-1)
        p = torch.cat([torch.ones_like(cos[:, :1]), 0.5 * (1 - cos)], 1).clamp(0, 1)
        if izin is not None:          # izin=False olan yerde sınır yok (ör. UTF-8 devam baytı: harfi ortadan bölme)
            p = p * izin.to(p.dtype)
        return p, p >= 0.5


EMA_UST = 1 - 1e-4     # ince ayarda 1-1e-3: log(1-P) gradyan sıçramasını 10 kat küçültür


def ema_tarama(x, P, blok=64):
    """z_t = P_t x_t + (1-P_t) z_{t-1} ; x [B,M,d], P [B,M]."""
    B, M, d = x.shape
    dt = x.dtype
    x, P = x.float(), P.float().clamp(1e-4, EMA_UST)
    pad = (blok - M % blok) % blok
    if pad:
        x = F.pad(x, (0, 0, 0, pad)); P = F.pad(P, (0, pad), value=0.5)
    n = (M + pad) // blok
    la = torch.log1p(-P).view(B, n, blok)
    cs = la.cumsum(-1)
    fark = cs[..., :, None] - cs[..., None, :]
    ust = torch.triu(torch.ones(blok, blok, dtype=torch.bool, device=x.device), 1)
    W = fark.masked_fill(ust, float("-inf")).exp() * P.view(B, n, 1, blok)
    ic = W @ x.view(B, n, blok, d)                                # [B,n,C,d]
    tasima = cs.exp()                                             # [B,n,C]
    # bloklar arası: h_i = A_i h_{i-1} + E_i  -> paralel tarama
    A, E = tasima[:, :, -1], ic[:, :, -1]                         # [B,n], [B,n,d]
    s = 1
    while s < n:
        Ao = torch.cat([A.new_ones(B, s), A[:, :-s]], 1)
        Eo = torch.cat([E.new_zeros(B, s, d), E[:, :-s]], 1)
        A, E = A * Ao, A[..., None] * Eo + E
        s *= 2
    h = torch.cat([E.new_zeros(B, 1, d), E[:, :-1]], 1)          # her bloktan önceki durum
    o = ic + tasima[..., None] * h[:, :, None, :]
    return o.reshape(B, n * blok, d)[:, :M].to(dt)


def oran_kaybi(p, b, N, maske=None):
    if maske is None:
        Fr, G = b.float().mean(), p.float().mean()
    else:
        m = maske.float(); s = m.sum().clamp(min=1)
        Fr, G = (b.float() * m).sum() / s, (p.float() * m).sum() / s
    return N / (N - 1) * ((N - 1) * Fr * G + (1 - Fr) * (1 - G)), Fr


class Asama(nn.Module):
    def __init__(self, d, d_ic, ic, n_kod, n_coz, n_bas, hedef_N):
        super().__init__()
        self.kod = nn.ModuleList([Blok(d, GDNKaristirici(d, n_bas)) for _ in range(n_kod)])
        self.kod_son = RMSNorm(d)
        self.yon = Yonlendirici(d)
        self.icer = nn.Linear(d, d_ic, bias=False)
        self.ic = ic
        self.disa = nn.Linear(d_ic, d, bias=False)
        self.art = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.art.weight.copy_(torch.eye(d))
        self.coz = nn.ModuleList([Blok(d, GDNKaristirici(d, n_bas)) for _ in range(n_coz)])
        self.coz_son = RMSNorm(d)
        self.N = hedef_N

    def forward(self, x, gecerli=None, izin=None):
        for blk in self.kod:
            x = blk(x)
        h = self.kod_son(x)
        p, b = self.yon(h, izin)
        if gecerli is not None:
            b = b & gecerli
        kayip, Fr = oran_kaybi(p, b, self.N, gecerli)
        sayi = b.sum(1)
        M = max(64, -(-int(sayi.max()) // 64) * 64)       # 64'ün katına yuvarla: az sayıda farklı şekil -> az derleme
        M = min(M, b.shape[1])
        sira = torch.argsort((~b).to(torch.int8), dim=1, stable=True)[:, :M]   # sınır konumları, sırayla
        z = torch.gather(h, 1, sira[..., None].expand(-1, -1, h.shape[-1]))
        Pc = torch.gather(p, 1, sira)
        ic_gecerli = torch.arange(M, device=x.device)[None] < sayi[:, None]
        zi, ic_kayip = self.ic(self.icer(z), ic_gecerli)
        zo = ema_tarama(self.disa(zi), Pc)
        idx = (b.long().cumsum(1) - 1).clamp(min=0)
        yukari = torch.gather(zo, 1, idx[..., None].expand(-1, -1, zo.shape[-1]))
        c = torch.where(b, p, 1 - p)
        c = c + (1 - c).detach()
        y = yukari * c[..., None].to(yukari.dtype) + self.art(h)
        for blk in self.coz:
            y = blk(y)
        istat = {"oran": (1 / Fr.clamp(min=1e-6)).detach(), "p": p, "sira": sira, "gecerli": gecerli}   # p/sira: yönlendirme kaybı için
        return self.coz_son(y), [(kayip, istat)] + ic_kayip


# ----------------------------------------------------------------------------- modeller
@dataclass
class EkinAyar:
    d: tuple = (256, 384, 640)          # bayt, aşama-1, ana ağ boyutları
    n_bas: tuple = (4, 6, 10)
    n_kod: tuple = (2, 2)
    n_coz: tuple = (2, 2)
    hedef_N: tuple = (3.0, 2.5)          # ≈ ek/hece, ≈ kelime
    ana_katman: int = 8
    n_akis: int = 4
    mtp: bool = True


class EkinH(nn.Module):
    def __init__(self, a: EkinAyar):
        super().__init__()
        self.a = a
        ana = AnaAg(a.d[2], a.ana_katman, a.n_bas[2], n_akis=a.n_akis)
        asama1 = Asama(a.d[1], a.d[2], ana, a.n_kod[1], a.n_coz[1], a.n_bas[1], a.hedef_N[1])
        self.govde = Asama(a.d[0], a.d[1], asama1, a.n_kod[0], a.n_coz[0], a.n_bas[0], a.hedef_N[0])
        self.gom = nn.Embedding(256, a.d[0])
        self.son = RMSNorm(a.d[0])
        self.bas = nn.Linear(a.d[0], 256, bias=False)
        if a.mtp:
            self.mtp = Blok(a.d[0], GDNKaristirici(a.d[0], a.n_bas[0]))
            self.mtp_son = RMSNorm(a.d[0])

    def forward(self, x):
        # UTF-8 devam baytlarında (10xxxxxx) bölme yasak: ç/ş/ğ/ı/ö/ü ortadan bölünmesin. İlk konum her zaman sınır
        # (pencere harf ortasında başlasa bile; yoksa ilk parçaya gelecekten bilgi sızar).
        izin = (x & 0xC0) != 0x80
        izin[:, 0] = True
        h, aux = self.govde(self.gom(x), izin=izin)
        logit = self.bas(self.son(h))
        logit2 = self.bas(self.mtp_son(self.mtp(h))) if self.a.mtp else None
        return logit, logit2, aux


@dataclass
class KontrolAyar:
    sozluk: int = 32000
    d: int = 512
    katman: int = 8
    n_bas: int = 8


class KontrolTransformer(nn.Module):
    """Qwen3 tarzı: RoPE, QK-norm, SwiGLU, bağlı gömme (kapısız attention)."""
    def __init__(self, a: KontrolAyar):
        super().__init__()
        self.gom = nn.Embedding(a.sozluk, a.d)
        self.bloklar = nn.ModuleList([Blok(a.d, KapiliAttention(a.d, a.n_bas), mlp_carpan=2.67) for _ in range(a.katman)])
        for b in self.bloklar:   # kapıyı kapat (düz attention): kapı ağırlığı 0 + büyük sabit yok -> sigmoid(0)=.5; sabit ölçek
            nn.init.zeros_(b.mix.kapi.weight); b.mix.kapi.weight.requires_grad_(False)
        self.son = RMSNorm(a.d)

    def forward(self, x):
        h = self.gom(x)
        for b in self.bloklar:
            h = b(h)
        return F.linear(self.son(h), self.gom.weight), None, []
