"""FineWeb-2 Türkçe: test parçası (tamamı) ve bir eğitim parçasının ilk satır grupları. Belgeler \\0 ile ayrılır."""
import io
import os
import sys
import time
import urllib.request
import pyarrow.parquet as pq
KOK = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/tur_Latn/"


class Uzak(io.RawIOBase):
    """HTTP aralık istekleriyle okunan dosya"""
    def __init__(s, url):
        s.url, s.p = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            s.n = int(r.headers["Content-Length"])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0):
        s.p = o if w == 0 else s.p + o if w == 1 else s.n + o
        return s.p
    def read(s, n=-1):
        n = s.n - s.p if n < 0 else min(n, s.n - s.p)
        for d in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(s.url, headers={"Range": f"bytes={s.p}-{s.p + n - 1}"}), timeout=120) as r:
                    b = r.read()
                break
            except Exception as h:
                print("yeniden", h, flush=True)
                time.sleep(5)
        s.p += len(b)
        return b


def al(dosya, cikti, en_cok):
    t, n = time.time(), 0
    f = pq.ParquetFile(Uzak(KOK + dosya))
    print(dosya, f.num_row_groups, "satır grubu", f.metadata.num_rows, "belge", flush=True)
    with open(cikti + ".yarim", "wb") as o:
        for g in range(f.num_row_groups):
            for x in f.read_row_group(g, columns=["text"])["text"].to_pylist():
                b = x.replace("\0", "").encode() + b"\0"
                o.write(b)
                n += len(b)
            if g % 10 == 0:
                print(f"{n / 1e6:.0f} MB {time.time() - t:.0f} sn", flush=True)
            if n >= en_cok:
                break
    os.replace(cikti + ".yarim", cikti)


if __name__ == "__main__":
    al("test/000_00000.parquet", "web_test.bin", 60e6)
    al("train/000_00001.parquet", "web_egitim.bin", 1.5e9)
