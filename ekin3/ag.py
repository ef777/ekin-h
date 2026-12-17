"""EKİN-3 ağı. Harf düzeyinde bir gövde (cümlenin tamamını iki yönden okur) ve üstünde kelime düzeyinde birkaç katman.

Harf çıktıları   : kelime başı, cümle sonu, kök sonu, ek sınırı, lemma harfi, düzeltilmiş yazım harfi
Kelime çıktıları : tür, ek etiketleri, birleşik kelimenin ikinci sözcüğü, cümle ögesi bağı (baş + bağ türü)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

HARFLER = "abcçdefgğhıijklmnoöprsştuüvyzqwxâîûABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWXÂÎÛ0123456789 \n.,;:!?'\"-()/%&*+=@#_[]’‘“”…–—"
DOLGU, BILINMEYEN, MASKE = 0, 1, 2
SOZLUK = {h: i + 3 for i, h in enumerate(dict.fromkeys(HARFLER))}
TERS = {i: h for h, i in SOZLUK.items()}
V = len(SOZLUK) + 3
SIL = BILINMEYEN                                                    # harf çıktılarında "bu harfi at"
DERLEM = ["?", "boun", "kenet", "imst", "penn", "tourism", "atis", "framenet"]
ONEK = 2                                                            # [başlangıç][boşluk] + metin + [satır sonu]


def kodla(m):
    return [SOZLUK.get(h, BILINMEYEN) for h in m]


class Norm(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.w = nn.Parameter(torch.ones(d))

    def forward(s, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * s.w


class Blok(nn.Module):
    """Yerel evrişim + çift yönlü dikkat + SwiGLU"""

    def __init__(s, d, h, birak=0.0):
        super().__init__()
        s.h, m = h, int(d * 8 / 3) // 16 * 16
        s.n1, s.n2, s.n3 = Norm(d), Norm(d), Norm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.qn, s.kn = Norm(d // h), Norm(d // h)
        s.kv, s.ko = nn.Conv1d(d, d, 7, padding=3, groups=d), nn.Linear(d, d, bias=False)
        s.w1, s.w3, s.w2 = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False)
        s.birak = nn.Dropout(birak)
        for w in (s.o, s.w2, s.ko):
            nn.init.zeros_(w.weight)

    def forward(s, x, donme, bos):
        B, L, d = x.shape
        x = x + s.ko(F.silu(s.kv(s.n3(x).transpose(1, 2)).transpose(1, 2)))
        q, k, v = s.qkv(s.n1(x)).view(B, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        c, sn = donme

        def don(t):
            a, b = t.float().chunk(2, -1)
            return torch.cat([a * c - b * sn, a * sn + b * c], -1).to(x.dtype)
        # Hazır SDPA yerine elle: Intel A770'te SDPA'nın geri yönü NaN üretiyor.
        a = (don(s.qn(q)) @ don(s.kn(k)).transpose(-1, -2)).float() * (d // s.h) ** -0.5
        a = a.masked_fill(bos, -1e4).softmax(-1).to(v.dtype)
        x = x + s.birak(s.o((a @ v).transpose(1, 2).reshape(B, L, d)))
        y = s.n2(x)
        return x + s.birak(s.w2(F.silu(s.w1(y)) * s.w3(y)))


class Ag(nn.Module):
    def __init__(s, d, n, kat, siniflar, baglar, birak=0.0):
        """siniflar: {"tur": [...], "Case": [...], ..., "ikinci": [...]}; baglar: bağ türleri"""
        super().__init__()
        s.d, s.siniflar, s.baglar = d, siniflar, baglar
        s.ayar = {"d": d, "n": n, "kat": kat}
        s.gom, s.derlem = nn.Embedding(V, d), nn.Embedding(len(DERLEM), d)
        s.blok = nn.ModuleList([Blok(d, d // 64, birak) for _ in range(n)])
        s.son = Norm(d)
        s.kok = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
        s.ek = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
        s.bolme = nn.Linear(d, 2)                                    # kelime başı, cümle sonu
        s.lemma, s.ekle = nn.Linear(d, V), nn.Linear(d, V)           # harfin lemmadaki karşılığı, arkasına girecek harf
        s.yaz, s.yaz_ekle = nn.Linear(d, V), nn.Linear(d, V)         # aynısı, kelimenin doğru yazılışı için
        s.kelime = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Dropout(birak))
        s.giris, s.cikis = nn.Linear(2 * d, d, bias=False), nn.Linear(d, 2 * d, bias=False)
        s.cumle = nn.ModuleList([Blok(d, d // 64, birak) for _ in range(kat)])
        s.boyut = [len(v) for v in siniflar.values()]
        s.cikti = nn.Linear(2 * d, 2 * sum(s.boyut))                 # iki sözcük yuvası: ev + ydi
        a, b, R = 256, 128, len(baglar)
        s.kok_dugum = nn.Parameter(torch.zeros(1, 1, 2 * d))         # cümlenin sanal kökü
        s.a_alt, s.a_bas = nn.Sequential(nn.Linear(2 * d, a), nn.SiLU(), nn.Dropout(birak)), nn.Sequential(nn.Linear(2 * d, a), nn.SiLU(), nn.Dropout(birak))
        s.b_alt, s.b_bas = nn.Sequential(nn.Linear(2 * d, b), nn.SiLU(), nn.Dropout(birak)), nn.Sequential(nn.Linear(2 * d, b), nn.SiLU(), nn.Dropout(birak))
        s.a_W, s.a_yan = nn.Parameter(torch.zeros(a, a)), nn.Linear(a, 1)
        s.b_W, s.b_iki = nn.Parameter(torch.zeros(R, b, b)), nn.Linear(2 * b, R)
        nn.init.normal_(s.a_W, std=a ** -1.0)
        nn.init.normal_(s.b_W, std=b ** -1.0)

    def _donme(s, n, dev):
        f = torch.outer(torch.arange(n, device=dev).float(), 10000.0 ** (-torch.arange(0, 64, 2, device=dev).float() / 64))
        return f.cos(), f.sin()

    def harfler(s, X, D):
        """X: [B, L], D: [B] -> gövde çıktısı h ve harf düzeyindeki bütün çıktılar"""
        h, m, f = s.gom(X) + s.derlem(D)[:, None], (X == DOLGU)[:, None, None, :], s._donme(X.shape[1], X.device)
        for b in s.blok:
            h = b(h, f, m)
        h = s.son(h)
        c = torch.cat([F.pad(h, (0, 0, 1, 0))[:, :-1], h], -1)       # i-1. ile i. harfin arası
        return h, {"kok": s.kok(c)[..., 0].float(), "ek": s.ek(c)[..., 0].float(), "bolme": s.bolme(h).float(),
                   "lemma": s.lemma(h).float(), "ekle": s.ekle(h).float(), "yaz": s.yaz(h).float(), "yaz_ekle": s.yaz_ekle(h).float()}

    def kelimeler(s, h, K, AY):
        """K: [B, W, L] kelimenin harflerinde 1; AY: [B, W, W] aynı cümledeyse 1.
        -> sınıflar [B, W, 2, toplam], baş puanı [B, W, 1 + W] (0 = cümlenin kökü), bağ için ara değerler"""
        # Dizinleme yerine maske çarpımı: A770 sürücüsü gather/scatter'ın geri yönünde çöküyor.
        ilk = K * (1 - F.pad(K, (1, 0))[..., :-1])
        son = K * (1 - F.pad(K, (0, 1))[..., 1:])
        ort = K / K.sum(-1, keepdim=True).clamp(min=1)
        k = s.kelime(torch.cat([a.to(h.dtype) @ h for a in (ilk, son, ort)], -1))
        y, f, bos = s.giris(k), s._donme(K.shape[1], K.device), (K.sum(-1) == 0)[:, None, None, :]
        for b in s.cumle:
            y = b(y, f, bos)
        k = k + s.cikis(y)
        kk = torch.cat([s.kok_dugum.to(k.dtype).expand(k.shape[0], -1, -1), k], 1)
        alt, bas = s.a_alt(k).float(), s.a_bas(kk).float()
        p = alt @ s.a_W.float() @ bas.transpose(1, 2) + F.linear(bas, s.a_yan.weight.float(), s.a_yan.bias.float()).transpose(1, 2)
        p = p.masked_fill(F.pad(AY, (1, 0), value=1.0) < .5, -1e4)
        return s.cikti(k).float().unflatten(-1, (2, -1)), p.float(), (s.b_alt(k).float(), s.b_bas(kk).float())

    def bag(s, ara, BAS):
        """BAS: [B, W, 1 + W] her kelimenin başı (bir-sıcak) -> bağ türü puanı [B, W, R]"""
        alt, bas = ara
        x = BAS @ bas
        y = torch.einsum("bwi,rij,bwj->bwr", alt, s.b_W.float(), x)
        return y.float() + F.linear(torch.cat([alt, x], -1), s.b_iki.weight.float(), s.b_iki.bias.float()).float()


def kaydet(m, yol, **ek):
    torch.save({"model": {k: v.detach().half().cpu() for k, v in m.state_dict().items()}, "ayar": m.ayar, "siniflar": m.siniflar, "baglar": m.baglar, **ek}, yol)


def yukle(yol, cihaz="cpu"):
    if str(yol).endswith(".safetensors"):
        import json
        from safetensors import safe_open
        with safe_open(yol, "pt") as f:
            c = json.loads(f.metadata()["ekin3"])
            c["model"] = {k: f.get_tensor(k) for k in f.keys()}
    else:
        c = torch.load(yol, map_location="cpu", weights_only=False)
    m = Ag(**c["ayar"], siniflar=c["siniflar"], baglar=c["baglar"])
    m.load_state_dict({k: v.float() for k, v in c["model"].items()})
    return m.to(cihaz).eval()
