"""Akrabalık tablosu: "kitap", " Kitap", " kitaplarımız" modele baştan akraba tanıtılır.

    from ekintok.akraba import tak, sok
    tak(model, "ekin2_64k_akraba.npz")     # eğitimden önce; gömme = parçanın kendisi + kök + ek + yazılış
    ... eğitim ...
    sok(model)                             # toplam tabloya yazılır, model yine sıradan bir modeldir
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize


class Akraba(nn.Module):
    """V x d gömme tablosuna özelliklerin toplamını ekler. Sıfırdan başlar: ilk adımda model hiç değişmez."""
    def __init__(s, tablo, d, satir=None, dtype=None):
        super().__init__()
        T = torch.from_numpy(np.asarray(tablo, np.int64))
        if satir and satir > len(T):                                  # sonradan eklenen özel parçaların akrabası yok
            T = F.pad(T, (0, 0, 0, satir - len(T)))
        s.register_buffer("tablo", T, persistent=False)
        s.ozellik = nn.Parameter(torch.zeros(int(T.max()), d, dtype=dtype))

    def forward(s, g):
        f = torch.cat([s.ozellik.new_zeros(1, s.ozellik.shape[1]), s.ozellik])
        return g + F.embedding_bag(s.tablo, f, mode="sum", padding_idx=0).to(g.dtype)


def _katmanlar(model):
    g, c = model.get_input_embeddings(), model.get_output_embeddings()
    return g, c if c is not None and c.weight.shape == g.weight.shape else None


def tak(model, tablo):
    """tablo: .npz yolu ya da dizi. Giriş ve çıkış gömmesi bağlıysa ikisi aynı toplamı, değilse ayrı toplamları kullanır."""
    if not isinstance(tablo, np.ndarray):
        tablo = np.load(tablo)["tablo"]
    g, c = _katmanlar(model)
    if len(tablo) > g.weight.shape[0]:
        raise ValueError(f"model sözlüğü ({g.weight.shape[0]}) tokenizer'dan ({len(tablo)}) küçük")
    bagli = c is not None and c.weight is g.weight
    yeni = lambda w: Akraba(tablo, w.shape[1], w.shape[0], w.dtype).to(w.device)
    p = yeni(g.weight)
    parametrize.register_parametrization(g, "weight", p)
    if c is not None:
        parametrize.register_parametrization(c, "weight", p if bagli else yeni(c.weight))
        if bagli:
            c.parametrizations.weight.original = g.parametrizations.weight.original
    return model


def sok(model):
    """toplamı tabloya yazar, ek parametreleri kaldırır"""
    g, c = _katmanlar(model)
    bagli = c is not None and parametrize.is_parametrized(c) and c.parametrizations.weight[0] is g.parametrizations.weight[0]
    W = g.weight.detach().clone()
    for k in (g, c):
        if k is not None and parametrize.is_parametrized(k):
            y = W if bagli else k.weight.detach().clone()
            parametrize.remove_parametrizations(k, "weight", leave_parametrized=False)
            k.weight = nn.Parameter(y)
    if bagli:
        c.weight = g.weight
    return model
