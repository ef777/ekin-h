"""EKİN-LM: kök hizalı tokenizer üstünde düz Transformer (RMSNorm, RoPE, QK-norm, SwiGLU, bağlı çıktı)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
BOYLAR = {"mini": (128, 2, 4), "kucuk": (384, 6, 6), "100M": (640, 12, 10), "150M": (768, 14, 12), "190M": (896, 14, 14), "270M": (1024, 14, 16)}


class Norm(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.w = nn.Parameter(torch.ones(d))

    def forward(s, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * s.w.to(x.dtype)


def don(t, c, si):
    a, b = t.float().chunk(2, -1)
    return torch.cat([a * c - b * si, a * si + b * c], -1).to(t.dtype)


class Blok(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        m, s.h = d * 8 // 3 // 64 * 64, h
        s.n1, s.n2, s.qn, s.kn = Norm(d), Norm(d), Norm(d // h), Norm(d // h)
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.w1, s.w3, s.w2 = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False)
        nn.init.zeros_(s.o.weight)
        nn.init.zeros_(s.w2.weight)

    def forward(s, x, c, si, bellek=None):
        b, L, d = x.shape
        q, k, v = s.qkv(s.n1(x)).view(b, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        q, k = don(s.qn(q), c, si), don(s.kn(k), c, si)
        if bellek is not None:
            if bellek:
                k, v = torch.cat([bellek[0], k], 2), torch.cat([bellek[1], v], 2)
            bellek[:] = [k, v]
        a = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), is_causal=L > 1)
        x = x + s.o(a.transpose(1, 2).reshape(b, L, d))
        y = s.n2(x)
        return x + s.w2(F.silu(s.w1(y)) * s.w3(y))


class LM(nn.Module):
    def __init__(s, V, d, n, h, T=1024):
        super().__init__()
        s.ayar = dict(V=V, d=d, n=n, h=h, T=T)
        s.g = nn.Embedding(V, d)
        nn.init.normal_(s.g.weight, std=.02)
        s.b = nn.ModuleList(Blok(d, h) for _ in range(n))
        s.s = Norm(d)
        f = torch.outer(torch.arange(T).float(), 10000.0 ** (-torch.arange(0, d // h, 2).float() / (d // h)))
        s.register_buffer("c", f.cos(), persistent=False)
        s.register_buffer("si", f.sin(), persistent=False)

    def forward(s, x, y=None, bellek=None):
        """y verilirse parça başına bedel (nat), verilmezse son parçanın çıktısı"""
        o = bellek[0][0].shape[2] if bellek and bellek[0] else 0
        L = x.shape[1]
        z = s.g(x) * 8
        for i, b in enumerate(s.b):
            z = b(z, s.c[o:o + L], s.si[o:o + L], None if bellek is None else bellek[i])
        z = s.s(z)
        if y is None:
            return F.linear(z[:, -1], s.g.weight).float()
        return F.cross_entropy(F.linear(z, s.g.weight).float().flatten(0, 1), y.flatten(), reduction="none", ignore_index=-100).view(y.shape)


def kaydet(m, yol, **ek):
    torch.save(dict(ayar=m.ayar, m={k: v.half().cpu().clone() for k, v in m.state_dict().items()}, **ek), yol)


def yukle(yol, cihaz):
    q = torch.load(yol, map_location="cpu", weights_only=True)
    m = LM(**q["ayar"])
    m.load_state_dict({k: v.float() for k, v in q["m"].items()})
    return m.to(cihaz).eval()


@torch.no_grad()
def uret(m, ids, en_cok=200, isi=.7, ust=.9, ceza=1.1, dur=(0, 1, 2)):
    """parça parça üretir; ust: olasılık toplamı eşiği, ceza: tekrar cezası"""
    cihaz, T = m.g.weight.device, m.ayar["T"]
    ids = list(map(int, ids))[-(T - en_cok):]
    B, x, yeni = [[] for _ in m.b], torch.tensor([ids], device=cihaz), []
    for _ in range(en_cok):
        with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=cihaz.type != "cpu"):
            l = m(x, bellek=B)[0]
        if yeni and ceza != 1:
            k = torch.tensor(sorted(set(yeni[-128:])), device=cihaz)
            l[k] = torch.where(l[k] > 0, l[k] / ceza, l[k] * ceza)
        if isi <= 0:
            t = int(l.argmax())
        else:
            p, i = (l / isi).softmax(-1).sort(descending=True)
            p = p * (p.cumsum(-1) - p < ust)
            t = int(i[torch.multinomial(p / p.sum(), 1)])
        if t in dur:
            break
        yeni.append(t)
        yield t
        x = torch.tensor([[t]], device=cihaz)
