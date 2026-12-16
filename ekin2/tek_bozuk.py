"""Yayınlanan tek modelin (son1) bozuk yazım sonuçları -> tek_bozuk.json"""
import json, sys, torch
import son_olc as S, ince as I
torch.xpu.set_per_process_memory_fraction(.6); m = S.yukle("son1.pt"); O = {}
for b in ("test", "dis"):
    for k in ("temiz", "ascii", "hata1"):
        C = S.B[b]; X = S.logla(S.ort([I.puanla(m, C, k)])); o = S.ozet(S.tablo(C, S.enb(X), None if k == "temiz" else X)); O[f"{b}|{k}"] = o; S.yaz(f"{b} {k}", o)
json.dump(O, open("tek_bozuk.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
