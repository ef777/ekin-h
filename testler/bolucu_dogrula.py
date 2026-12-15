"""Bölücüyü modelden ayırır, tam modelle aynı sınırları verdiğini doğrular, hızını ölçer, kaydeder."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from safetensors.torch import save_file
from ekin.model import EkinH, EkinAyar, Asama
from ekin.bolucu import Bolucu
torch.xpu.set_per_process_memory_fraction(0.4)
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
b, a = Bolucu.modelden(ck)

save_file({k: v.float().contiguous() for k, v in b.state_dict().items()}, "ekin_bolucu.safetensors", metadata={"ayar": json.dumps(a)})
print("bölücü", sum(p.numel() for p in b.parameters()) / 1e6, "M parametre |", a, "|", os.path.getsize("ekin_bolucu.safetensors") / 1e6, "MB")
b = Bolucu.yukle("ekin_bolucu.safetensors", "xpu")
m = EkinH(EkinAyar(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["ayar"].items()})).to("xpu").eval(); m.load_state_dict(ck["model"])
v = np.fromfile("veri/dogrulama.bin", dtype=np.uint8)
bel = [d[:2000].decode("utf-8", "ignore") for d in v.tobytes().split(b"\x00") if len(d) > 300][:200]
n = f1 = f2 = t1 = t2 = 0
for d in bel:
    x = torch.tensor([list(d.encode())], device="xpu"); kay = []
    hk = [q.yon.register_forward_hook(lambda mo, i, o: kay.append(o[1][0].cpu())) for q in m.modules() if isinstance(q, Asama)]
    with torch.no_grad(): m(x)
    for h in hk: h.remove()
    b1, b2 = (t[0].cpu() for t in b(x))
    pos = torch.nonzero(kay[0]).flatten(); r2 = torch.zeros_like(b1); r2[pos[kay[1][:len(pos)]]] = True
    n += len(b1); f1 += int((kay[0] != b1).sum()); f2 += int((r2 != b2).sum()); t1 += int(b1.sum()); t2 += int(b2.sum())
print(f"tam model ile fark: {n} bayt, ek sınırı {f1}/{t1}, kelime sınırı {f2}/{t2}")
for B in (1, 8, 32):
    x = torch.tensor(np.stack([v[i * 2048:(i + 1) * 2048] for i in range(B)]), device="xpu").long()
    for _ in range(4): torch.xpu.synchronize(); t = time.time(); b(x); torch.xpu.synchronize(); s = time.time() - t
    print(f"A770 hız B={B}: {B*2048/s/1e3:.0f} KB/sn, tepe {torch.xpu.max_memory_allocated()/1e9:.1f} GB", flush=True)
b = b.cpu(); x = torch.tensor(np.stack([v[i * 2048:(i + 1) * 2048] for i in range(4)])).long()
for _ in range(2): t = time.time(); b(x); s = time.time() - t
print(f"CPU hız: {4*2048/s/1e3:.0f} KB/sn")
from tokenizers import Tokenizer
bt = Tokenizer.from_file("veri/bilge_tokenizer.json"); M = v[:4_000_000].tobytes().decode("utf-8", "ignore").split("\x00")
t = time.time(); [bt.encode(q, add_special_tokens=False) for q in M]; print(f"Bilge CPU tek tek: {4e3/(time.time()-t):.0f} KB/sn")
t = time.time(); bt.encode_batch(M, add_special_tokens=False); print(f"Bilge CPU toplu: {4e3/(time.time()-t):.0f} KB/sn")
for c in ["Evlerimizden çıkıp İstanbul'daki arkadaşlarımızla buluştuk.", "Selam", "a", "ş", "Kedi uyudu."]: print(b.bol(c))
