"""Büyük boyun kelime katmanı: BERTurk (dbmdz/bert-base-turkish-128k-cased, MIT) üstünde tür, ek etiketi, cümle ögeleri. Yalnız UD eğitim cümleleriyle ince ayarlı."""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .ag import DERLEM


class BertKat(nn.Module):
    def __init__(s, d=768, h=12):
        super().__init__()
        s.h, s.qkv, s.o, s.n1, s.n2 = h, nn.Linear(d, 3 * d), nn.Linear(d, d), nn.LayerNorm(d, 1e-12), nn.LayerNorm(d, 1e-12)
        s.w1, s.w2, s.birak = nn.Linear(d, 4 * d), nn.Linear(4 * d, d), nn.Dropout(.1)

    def forward(s, x, bos):
        B, L, d = x.shape
        q, k, v = s.qkv(x).view(B, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)).float() / (d // s.h) ** .5
        a = s.birak(a.masked_fill(bos, -1e4).softmax(-1)).to(v.dtype)
        x = s.n1(x + s.birak(s.o((a @ v).transpose(1, 2).reshape(B, L, d)))).to(v.dtype)
        return s.n2(x + s.birak(s.w2(F.gelu(s.w1(x))))).to(v.dtype)


class Bert(nn.Module):
    """transformers.BertModel ile aynı hesap; A770 sürücüsünün çöktüğü işlemler kullanılmadan"""
    def __init__(s):
        super().__init__()
        s.gom, s.yer, s.tur, s.n = nn.Embedding(128000, 768), nn.Parameter(torch.zeros(512, 768)), nn.Parameter(torch.zeros(768)), nn.LayerNorm(768, 1e-12)
        s.kat, s.birak = nn.ModuleList(BertKat() for _ in range(12)), nn.Dropout(.1)

    def agirlik(s, yer):
        from safetensors.torch import load_file
        W = {k.removeprefix("bert.").replace("gamma", "weight").replace("beta", "bias"): v for k, v in load_file(os.path.join(yer, "model.safetensors")).items()}
        g = "embeddings."
        Y = {"gom.weight": W[g + "word_embeddings.weight"], "yer": W[g + "position_embeddings.weight"], "tur": W[g + "token_type_embeddings.weight"][0], "n.weight": W[g + "LayerNorm.weight"], "n.bias": W[g + "LayerNorm.bias"]}
        for i in range(12):
            e = f"encoder.layer.{i}."
            for p in ("weight", "bias"):
                Y[f"kat.{i}.qkv.{p}"] = torch.cat([W[f"{e}attention.self.{q}.{p}"] for q in ("query", "key", "value")])
                for y, z in (("o", "attention.output.dense"), ("n1", "attention.output.LayerNorm"), ("w1", "intermediate.dense"), ("w2", "output.dense"), ("n2", "output.LayerNorm")):
                    Y[f"kat.{i}.{y}.{p}"] = W[f"{e}{z}.{p}"]
        s.load_state_dict(Y)
        return s

    def forward(s, X, ek=0):
        x = s.birak(s.n(s.gom(X) + s.yer[:X.shape[1]] + s.tur + ek))
        bos = (X == 0)[:, None, None, :]
        for k in s.kat:
            x = k(x, bos)
        return x


class Ogretmen(nn.Module):
    def __init__(s, siniflar, baglar, birak=.2, hazir=None):
        super().__init__()
        s.siniflar, s.baglar, s.boyut = siniflar, baglar, [len(v) for v in siniflar.values()]
        s.bert = Bert().agirlik(hazir) if hazir else Bert()
        s.derlem = nn.Embedding(len(DERLEM), 768)
        nn.init.normal_(s.derlem.weight, std=.02)
        d, a, b, R = 768, 512, 128, len(baglar)
        s.kelime = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Dropout(birak))
        s.cikti, s.kok = nn.Linear(d, 2 * sum(s.boyut)), nn.Parameter(torch.zeros(1, 1, d))
        s.a_alt, s.a_bas, s.b_alt, s.b_bas = (nn.Sequential(nn.Linear(d, x), nn.SiLU(), nn.Dropout(birak)) for x in (a, a, b, b))
        s.a_W, s.a_yan, s.b_W, s.b_iki = nn.Parameter(torch.randn(a, a) / a), nn.Linear(a, 1), nn.Parameter(torch.randn(R, b, b) / b), nn.Linear(2 * b, R)

    def forward(s, X, D, ILK, ORT):
        h = s.bert(X, s.derlem(D)[:, None])
        k = s.kelime(torch.cat([ILK.to(h.dtype) @ h, ORT.to(h.dtype) @ h], -1))
        kk = torch.cat([s.kok.to(k.dtype).expand(len(k), -1, -1), k], 1)
        alt, bas = s.a_alt(k).float(), s.a_bas(kk).float()
        p = (alt @ s.a_W.float() @ bas.transpose(1, 2) + F.linear(bas, s.a_yan.weight.float(), s.a_yan.bias.float()).transpose(1, 2)).float()
        p = p.masked_fill((F.pad(ORT.sum(-1), (1, 0), value=1.0) == 0)[:, None], -1e4)
        return s.cikti(k).float().unflatten(-1, (2, -1)), p, (s.b_alt(k).float(), s.b_bas(kk).float())

    def bag(s, ara, B):
        x = B @ ara[1]
        return torch.einsum("bwi,rij,bwj->bwr", ara[0], s.b_W.float(), x).float() + F.linear(torch.cat([ara[0], x], -1), s.b_iki.weight.float(), s.b_iki.bias.float()).float()


class Buyuk:
    """yol: ekin3_buyuk.pt; vocab.txt paketin içinde"""
    def __init__(s, yol, ag, cihaz):
        from tokenizers import BertWordPieceTokenizer
        c = torch.load(yol, map_location="cpu", weights_only=True)
        assert c["siniflar"] == ag.siniflar and c["baglar"] == ag.baglar
        s.m = Ogretmen(c["siniflar"], c["baglar"])
        s.m.load_state_dict({k: v.float() for k, v in c["m"].items()})
        s.m.to(cihaz).eval()
        s.t, s.cihaz, s.onbellek = BertWordPieceTokenizer(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab.txt"), lowercase=False, strip_accents=False, clean_text=True), cihaz, {}
        s.cls, s.sep = s.t.token_to_id("[CLS]"), s.t.token_to_id("[SEP]")

    def _no(s, w):
        if w not in s.onbellek:
            s.onbellek[w] = s.t.encode(w, add_special_tokens=False).ids[:24] or [1]
        return s.onbellek[w]

    @torch.no_grad()
    def kelimeler(s, KEL, derlem, W):
        """KEL: cümle başına kelime listesi; W: kelime ekseninin boyu -> Ogretmen.forward çıktısı"""
        P = []
        for c in KEL:
            I, B = [s.cls], []
            for w in c:
                B.append(len(I))
                I += s._no(w)
            P.append((I[:511] + [s.sep], [min(b, 510) for b in B]))
        L = (max(len(i) for i, _ in P) + 15) // 16 * 16
        X, ILK, ORT = np.zeros((len(P), L), np.int64), np.zeros((len(P), W, L), np.float32), np.zeros((len(P), W, L), np.float32)
        for i, (I, B) in enumerate(P):
            X[i, :len(I)] = I
            for w, (a, z) in enumerate(zip(B, B[1:] + [len(I) - 1])):
                z = max(z, a + 1)
                ILK[i, w, a], ORT[i, w, a:z] = 1, 1 / (z - a)
        X, ILK, ORT = (torch.from_numpy(v).to(s.cihaz) for v in (X, ILK, ORT))
        with torch.autocast(s.cihaz.split(":")[0], dtype=torch.bfloat16, enabled=s.cihaz != "cpu"):
            return s.m(X, torch.full((len(P),), derlem, device=s.cihaz), ILK, ORT)
