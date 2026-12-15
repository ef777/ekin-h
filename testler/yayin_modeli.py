"""Modeli fp16 safetensors'a çevirir ve BPB'nin değişmediğini ölçer."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch; from safetensors.torch import save_file, load_file
import egit; from ekin.model import EkinH, EkinAyar
torch.xpu.set_per_process_memory_fraction(0.5)
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); ay = ck["ayar"]; Y = "ekin_h_205m.safetensors"
save_file({k: v.half().contiguous() for k, v in ck["model"].items()}, Y, metadata={"ayar": json.dumps(ay)})
m = EkinH(EkinAyar(**{k: tuple(v) if isinstance(v, list) else v for k, v in ay.items()})).to("xpu").eval()
for ad, w in (("fp32", ck["model"]), ("fp16", load_file(Y))):
    m.load_state_dict(w); print(ad, "BPB L=4096:", round(egit.degerlendir_ekin(m, 4096, B=4), 4), flush=True)
print(ay, os.path.getsize(Y) / 1e6, "MB")
