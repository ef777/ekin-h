"""Metni kök ve eklerine ayırır. Dil modeli gerekmez, CPU'da çalışır.

  python bol.py "Evlerimizden çıkıp buluştuk."        # |  ek sınırı     ‖  kelime sınırı
  python bol.py --json < metin.txt                     # satır başına bir JSON listesi
"""
import sys, json, argparse
from ekin.bolucu import Bolucu

ap = argparse.ArgumentParser()
ap.add_argument("metin", nargs="*")
ap.add_argument("--agirlik", default="ekin_bolucu.safetensors")
ap.add_argument("--cihaz", default="cpu", help="cpu, cuda veya xpu")
ap.add_argument("--json", action="store_true")
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8"); sys.stdin.reconfigure(encoding="utf-8")
b = Bolucu.yukle(a.agirlik, a.cihaz)
for s in a.metin or (l.rstrip("\n") for l in sys.stdin):
    r = b.bol(s)
    print(json.dumps(r, ensure_ascii=False) if a.json else " ‖ ".join("|".join(k) for k in r))
