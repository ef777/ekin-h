"""Hugging Face uyumlu yüz: transformers eğitim kodlarında olduğu gibi kullanılır.

    from ekintok.hf import EkinTokenizer
    t = EkinTokenizer("64k");  t("Kitaplarımızı getirdiler.", return_tensors="pt")
"""
import os
import shutil
from transformers import PreTrainedTokenizer
from . import Tokenizer, dosya

# Baytların yazılabilir karşılıkları (GPT-2 düzeni)
_B = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_C = dict(zip(_B, map(chr, _B))) | {b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in _B)}
_T = {c: b for b, c in _C.items()}

OZEL = ("<|sistem|>", "<|kullanici|>", "<|asistan|>", "<|arac|>", "<|dusun|>", "<|/dusun|>") + tuple(f"<|ayrik{i}|>" for i in range(7))
SOHBET = "{% for m in messages %}{{ {'system': '<|sistem|>', 'user': '<|kullanici|>', 'assistant': '<|asistan|>', 'tool': '<|arac|>'}[m['role']] + m['content'] + eos_token }}{% endfor %}{% if add_generation_prompt %}<|asistan|>{% endif %}"


class EkinTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "ekin.ekt"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(s, vocab_file, bos_token="<|bas|>", eos_token="<|son|>", pad_token="<|dolgu|>", **k):
        s._yol = vocab_file = dosya(vocab_file)
        s._t = Tokenizer(vocab_file)
        k.setdefault("additional_special_tokens", list(OZEL))
        s._ad = [s._t.isaret.get(i) or "".join(_C[b] for b in s._t.coz_bayt([i])) for i in range(len(s._t))]
        s._no = {a: i for i, a in enumerate(s._ad)}
        k.setdefault("chat_template", SOHBET)
        super().__init__(bos_token=bos_token, eos_token=eos_token, pad_token=pad_token, **k)

    @property
    def vocab_size(s):
        return len(s._ad)

    def get_vocab(s):
        return s._no | s.added_tokens_encoder

    def _tokenize(s, metin, **k):
        return [s._ad[i] for i in s._t.kodla(metin)]

    def _convert_token_to_id(s, a):
        return s._no.get(a)

    def _convert_id_to_token(s, i):
        return s._ad[i]

    def convert_tokens_to_string(s, A):
        return s._t.coz([s._no[a] for a in A])                           # numaralardan: büyük harf işaretleri ancak böyle çözülür

    def save_vocabulary(s, klasor, filename_prefix=None):
        y = os.path.join(klasor, (filename_prefix + "-" if filename_prefix else "") + "ekin.ekt")
        if os.path.abspath(y) != os.path.abspath(s._yol):
            shutil.copyfile(s._yol, y)
        return (y,)
