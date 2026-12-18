import sys, pickle; sys.path.insert(0, ".")
from ekintok.hf import EkinTokenizer
from ekintok import Tokenizer
t = EkinTokenizer("../tok/son/ekin2_64k.ekt")
s = "İSTANBUL'DA Zürafanın YAPILANLARDAN Bu konuda, ancak 2026 yılında gözlükçülerimizden\n\n    def f(x):\t# kod 👍🏽"
i = t(s)["input_ids"]; print(t.convert_ids_to_tokens(i)[:8], t.decode(i) == s, len(t), t.bos_token_id, t.eos_token_id, t.pad_token_id)
c = t.apply_chat_template([{"role": "user", "content": "Merhaba"}, {"role": "assistant", "content": "Selam!"}, {"role": "user", "content": "Nasılsın?"}], add_generation_prompt=True, tokenize=False); print(c, t(c)["input_ids"][:3])
t.save_pretrained("../gecici/hf_tok"); u = EkinTokenizer.from_pretrained("../gecici/hf_tok"); print("kaydet/yükle:", u(c)["input_ids"] == t(c)["input_ids"], len(u))
b = t(["kısa", "biraz daha uzun bir cümle"], padding=True); print(b["attention_mask"])
p = pickle.loads(pickle.dumps(Tokenizer("../tok/son/ekin2_64k.ekt"))); print("pickle", p.parcala("kitaplarımızdan"))
print("işaretli parçalar:", t.convert_ids_to_tokens(t("YAPILANLARDAN İstanbul")["input_ids"]))
print("ayrı ayrı çözülünce:", [t.decode([x]) for x in t("YAPILANLAR")["input_ids"]], "| hepsi:", t.decode(t("YAPILANLAR")["input_ids"]))
print("ad tekrarı yok:", len(set(t._ad)) == len(t._ad))
