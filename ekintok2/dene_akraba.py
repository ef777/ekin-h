import copy, sys, numpy as np, torch
sys.path.insert(0, ".")
from ekintok.akraba import tak, sok
from transformers import LlamaConfig, LlamaForCausalLM
for bagli in (True, False):
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=64010, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, tie_word_embeddings=bagli))
    x = torch.randint(0, 64000, (2, 16)); a = m(x).logits; n0 = sum(p.numel() for p in m.parameters()); A0 = set(m.state_dict())
    tak(m, "../tok/son/ekin2_64k_akraba.npz"); b = m(x).logits
    o = torch.optim.AdamW(m.parameters(), lr=1e-2); L = []
    for _ in range(8):
        k = m(x, labels=x).loss; k.backward(); o.step(); o.zero_grad(); L.append(round(k.item(), 2))
    f = m.model.embed_tokens.parametrizations.weight[0].ozellik; c = m(x).logits; n1 = sum(p.numel() for p in m.parameters())
    sok(m); d = m(x).logits
    print("bağlı" if bagli else "ayrı", "| başta aynı:", torch.allclose(a, b), "| özellik öğreniyor:", bool(f.abs().sum() > 0), "| kayıp", L[0], "->", L[-1], "| sökünce aynı:", torch.allclose(c, d, atol=1e-5), "| parametre", n0, n1, sum(p.numel() for p in m.parameters()), "| anahtarlar aynı:", set(m.state_dict()) == A0, "| hâlâ bağlı:", m.lm_head.weight is m.model.embed_tokens.weight)
    m.save_pretrained("../gecici/hf_dene"); z = LlamaForCausalLM.from_pretrained("../gecici/hf_dene"); print("   kaydet/yükle aynı:", torch.allclose(z(x).logits, d, atol=1e-5))
