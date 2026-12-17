"""EKİN-3: EKİN-2'nin gövdesi + üç yeni çıktı: kökün sözlük hâli, kelime türü, ek etiketleri."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import veri3                                  # v2'yi yola ekler
import model as M                             # EKİN-2 gövdesi (v2/model.py)

DERLEM = ["?", "boun", "kenet", "imst", "penn", "tourism", "atis", "framenet"]
ONEK = 2                                      # [cümle başı][boşluk]
SIL = M.BILINMEYEN                            # lemma harfi hedefinde "bu harfi at"


class Ekin3(nn.Module):
    def __init__(s, d, n, siniflar, birak=0.0, kat=0):
        """siniflar: {"tur": [...], "Case": [...], ..., "ikinci": [...]}; ilk öğe her zaman 'yok' ('_').
        kat: kelime düzeyinde çalışan ek katman sayısı (cümle bağlamı)."""
        super().__init__()
        s.siniflar = siniflar
        s.g = M.Ekin2(d, n, d // 64, birak)
        s.derlem = nn.Embedding(len(DERLEM), d)
        s.lemma = nn.Linear(d, M.V)                                                  # kök harfinin lemmadaki karşılığı
        s.ekle = nn.Linear(d, M.V)                                                   # arkasına girecek harf (0 = yok)
        s.kelime = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Dropout(birak))
        s.giris = nn.Linear(2 * d, d, bias=False) if kat else None
        s.cumle = nn.ModuleList([M.Blok(d, d // 64, birak) for _ in range(kat)])
        s.cikis = nn.Linear(d, 2 * d, bias=False) if kat else None
        for b in s.cumle:
            for w in (b.o, b.w2, b.ko):
                nn.init.zeros_(w.weight)
        s.boyut = [len(v) for v in siniflar.values()]
        s.cikti = nn.Linear(2 * d, 2 * sum(s.boyut))                                 # iki sözcük yuvası: ev + ydi

    def forward(s, X, D, K):
        """X: [B, L] harfler, D: [B] derlem, K: [B, W, L] kelimenin harflerinde 1.
        -> kök sonu puanı, ek sınırı, lemma harfi, eklenecek harf, kelime sınıfları [B, W, 2, toplam]"""
        g, L = s.g, X.shape[1]
        hd = g.ayar["d"] // g.ayar["h"]
        donme = lambda n: torch.outer(torch.arange(n, device=X.device).float(), 10000.0 ** (-torch.arange(0, hd, 2, device=X.device).float() / hd))
        f = donme(L)
        h, m = g.gom(X) + s.derlem(D)[:, None], (X == M.DOLGU)[:, None, None, :]
        for b in g.blok:
            h = b(h, (f.cos(), f.sin()), m)
        h = g.son(h)
        kok, ek = g.sinir(h)
        # Dizinleme yerine maske çarpımı: A770 sürücüsü gather/scatter'ın geri yönünde çöküyor.
        ilk = K * (1 - F.pad(K, (1, 0))[..., :-1])
        son = K * (1 - F.pad(K, (0, 1))[..., 1:])
        ort = K / K.sum(-1, keepdim=True).clamp(min=1)
        k = s.kelime(torch.cat([a.to(h.dtype) @ h for a in (ilk, son, ort)], -1))
        if s.cumle:
            f, bos = donme(K.shape[1]), (K.sum(-1) == 0)[:, None, None, :]
            y = s.giris(k)
            for b in s.cumle:
                y = b(y, (f.cos(), f.sin()), bos)
            k = k + s.cikis(y)
        return kok, ek, s.lemma(h).float(), s.ekle(h).float(), s.cikti(k).float().unflatten(-1, (2, -1))


def yukle3(yol, cihaz):
    c = torch.load(yol, map_location="cpu", weights_only=False)
    m = Ekin3(c["ayar"]["d"], c["ayar"]["n"], c["siniflar"], kat=c["ayar"].get("kat", 0))
    m.load_state_dict({k: v.float() for k, v in c["model"].items()})
    return m.to(cihaz).eval()
