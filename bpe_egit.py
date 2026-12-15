"""Kontrol modeli için 32K bayt-düzeyi BPE (Türkçe ön-bölme kuralları) + egitim.bin'i tokenleştir."""
import os, sys, numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, Regex

KOK = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(KOK, "veri")

# Türkçe kuralları: kesme işaretli ek ayrı parça ('da, 'nın), harf dizileri (İ/ı/ş/ğ dahil \p{L}),
# rakamlar tek tek, noktalama, boşluk.
DESEN = r"'\p{L}+| ?\p{L}+\p{M}*| ?\p{N}|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def belgeler(yol, max_mb=None, blok=32 << 20):
    """Akışlı okuma: belleğe tüm dosyayı almaz."""
    sinir = int(max_mb * 1e6) if max_mb else None
    okunan, artik = 0, b""
    with open(yol, "rb") as f:
        while True:
            parca = f.read(blok)
            if not parca:
                break
            okunan += len(parca)
            parcalar = (artik + parca).split(b"\x00")
            artik = parcalar.pop()
            for d in parcalar:
                if d:
                    yield d.decode("utf-8", "ignore")
            if sinir and okunan >= sinir:
                return
    if artik:
        yield artik.decode("utf-8", "ignore")


def egit(max_mb=250):
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(DESEN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=32000, special_tokens=["<|ayr|>"], min_frequency=2,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(belgeler(os.path.join(VERI, "egitim.bin"), max_mb), tr)
    tok.save(os.path.join(VERI, "bpe32k.json"))
    return tok


def kodla(tok):
    ayr = tok.token_to_id("<|ayr|>")
    out = open(os.path.join(VERI, "egitim_bpe.bin"), "wb")
    parti, n_tok, n_bayt = [], 0, 0
    def bosalt():
        nonlocal n_tok
        for e in tok.encode_batch(parti):
            a = np.asarray(e.ids + [ayr], dtype=np.uint16)
            a.tofile(out); n_tok += len(a)
    for d in belgeler(os.path.join(VERI, "egitim.bin")):
        parti.append(d); n_bayt += len(d.encode("utf-8")) + 1
        if len(parti) >= 5000:
            bosalt(); parti = []
            print(f"{n_bayt/1e6:.0f} MB -> {n_tok/1e6:.1f}M token", flush=True)
    if parti:
        bosalt()
    out.close()
    print(f"toplam {n_bayt/1e6:.0f} MB, {n_tok/1e6:.1f}M token, {n_bayt/n_tok:.2f} bayt/token")


def kelime_basina(tok, n_mb=5):
    """Kelime başına token (Bilge-9B: 1.53, Qwen3: 2.66 — Vikipedi)."""
    import re
    metin = " ".join(list(belgeler(os.path.join(VERI, "dogrulama.bin"), n_mb)))
    kel = len(re.findall(r"\S+", metin))
    t = sum(len(e.ids) for e in tok.encode_batch([metin[i:i + 100000] for i in range(0, len(metin), 100000)]))
    print(f"kelime başına token: {t/kel:.3f}  (bayt/token {len(metin.encode())/t:.2f})")


if __name__ == "__main__":
    tok = egit() if "kodla" not in sys.argv else Tokenizer.from_file(os.path.join(VERI, "bpe32k.json"))
    kelime_basina(tok)
    if "egit" not in sys.argv:
        kodla(tok)
