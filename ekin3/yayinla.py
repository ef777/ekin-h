"""ekin3.pt -> yayın dosyaları.   python -m ekin3.yayinla <klasör>"""
import json, os, shutil, sys
import torch
from safetensors.torch import save_file
from .veri import BURASI
c = torch.load(os.path.join(BURASI, "ekin3.pt"), map_location="cpu", weights_only=False)
save_file({k: v.contiguous() for k, v in c["model"].items()}, os.path.join(sys.argv[1], "ekin3.safetensors"), metadata={"ekin3": json.dumps({k: c[k] for k in ("ayar", "siniflar", "baglar")}, ensure_ascii=False)})
for a, b in (("ozel.pt", "ekin3_ozel.pt"), ("buyuk.pt", "ekin3_buyuk.pt")):
    shutil.copyfile(os.path.join(BURASI, a), os.path.join(sys.argv[1], b))
