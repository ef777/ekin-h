import json, time, torch, pickle, sys
from safetensors.torch import save_file
c = torch.load("son1.pt", map_location="cpu", weights_only=False); save_file({k: v.contiguous() for k, v in c["model"].items()}, "ekin2_bolucu.safetensors", {"ayar": json.dumps(c["ayar"])})
from bolucu import Bolucu2; from olcu import *; from veri import kucuk
torch.set_num_threads(6); b = Bolucu2.yukle("ekin2_bolucu.safetensors"); print(sum(p.numel() for p in b.ag.parameters()) / 1e6, "M")
for t in ["Kitaplarımızı okudular mı?", "Öğretmenlerimizin söylediklerini anlayamadık.", "gozlukculerden aldigim gozlugu kaybettim", "Evlerimizden çıkıp buluştuk.", "Elindeki mendille gözlerini sildi.", "Yüzde yüz haklısın, yüzde kırışık var, denizde yüzdük.", "Ankara'dan İstanbul'a gelen trenin vagonları", "Bu adamın alın yazısı, yarın alın şunu.", "Çekoslovakyalılaştıramadıklarımızdanmışsınızcasına", "bugün haavlar çok güzle gidelim mi parkaa"]: print(" ".join("|".join([k] + e) for k, e in b.bol(t)))
C = bolum()["test"]; S = [x.metin for x in C][:800]; t = time.time(); T = []; 
for c_ in C[:800]:
    D = {(x, y): k - x for x, y, k, _ in b.sinirlar(c_.metin)}; T.append([D.get((k.bas, k.bas + len(k.metin)), len(k.metin)) for k in c_.kelimeler])
print("cümle cümle CPU:", round(sum(len(s.encode()) for s in S) / 1e3 / (time.time() - t), 1), "KB/sn"); satir("paket, ilk 800 test cümlesi", olc(C[:800], T)); P = pickle.load(open("tahmin.pkl", "rb"))["test"]["EKİN-2"][:800]; satir("ölçüm kodu, aynı cümleler", olc(C[:800], P)); print("fark:", sum(a != q for x, y in zip(T, P) for a, q in zip(x, y)), "/", sum(map(len, T)))
t = time.time(); b.sinirlar("\n".join(S)); print("toplu CPU:", round(sum(len(s.encode()) for s in S) / 1e3 / (time.time() - t), 1), "KB/sn")
