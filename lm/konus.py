"""Terminalde sohbet:  python konus.py sohbet.pt ekin_tok_64k.ekt      (model önceki soruları hatırlamaz)"""
import os
import sys
import torch
from ag import uret, yukle
from ekintok import Tokenizer
C = "cuda" if torch.cuda.is_available() else "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() and not os.environ.get("CPU") else "cpu"
m, t = yukle(sys.argv[1], C), Tokenizer(sys.argv[2])
while True:
    s = input("\nSEN : ").strip()
    if not s:
        break
    y, son = [], ""
    print("EKİN: ", end="", flush=True)
    for p in uret(m, [0, 1, *t.kodla(s), 2], 250, isi=.6):
        y.append(p)
        z = t.coz(y)
        if not z.endswith("�"):
            print(z[len(son):], end="", flush=True)
            son = z
    print()
