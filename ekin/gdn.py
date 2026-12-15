"""Gated DeltaNet çekirdeği.

Önce flash-linear-attention (Triton, XPU destekli olabilir) denenir; yoksa saf PyTorch parçalı (chunk) sürüm.

Tekrar bağıntısı (baş başına, S: dk x dv):
    S_t = a_t * (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T
    o_t = S_t^T q_t
a_t = exp(g_t)  (g<=0 log-sönüm), b_t in (0,1), q,k L2-normalize.
"""
import torch
import torch.nn.functional as F

_FLA = None


def fla_var():
    global _FLA
    import os
    if os.environ.get("EKIN_TORCH_GDN") == "1":
        return False
    if _FLA is None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa
            _FLA = chunk_gated_delta_rule
        except Exception:
            _FLA = False
    return _FLA


def _birim_alt_ucgen_ters(A: torch.Tensor) -> torch.Tensor:
    """(I + A)^-1, A kesin alt üçgen [.., C, C]. Bloklu ters alma: 16'lık bloklar ileri yerine koyma,
    sonra 2x2 blok birleştirme. Sadece matmul + küçük döngü."""
    C = A.shape[-1]
    I = torch.eye(C, device=A.device, dtype=A.dtype)
    # taban: 16x16 köşegen bloklar için ileri yerine koyma (T = (I+A)^-1)
    b = 16 if C >= 16 else C
    nb = C // b
    Ab = A.unflatten(-2, (nb, b)).unflatten(-1, (nb, b))  # [..., nb, b, nb, b]
    diag = torch.stack([Ab[..., i, :, i, :] for i in range(nb)], dim=-3)  # [..., nb, b, b]
    N = -diag
    # X = N + N X  (satır satır, yerinde değişiklik yok -> autograd güvenli)
    satirlar = [N[..., 0, :]]
    for i in range(1, b):
        onceki = torch.stack(satirlar, -2)                       # [..., i, b]
        satirlar.append(N[..., i, :] + (N[..., i, :i, None] * onceki).sum(-2))
    T = torch.stack(satirlar, -2) + torch.eye(b, device=A.device, dtype=A.dtype)
    # blokları birleştir: inv([[P,0],[Q,R]]) = [[Pi,0],[-Ri Q Pi, Ri]]
    bloklar = [T[..., i, :, :] for i in range(nb)]
    boy = b
    while len(bloklar) > 1:
        yeni = []
        for j in range(0, len(bloklar), 2):
            Pi, Ri = bloklar[j], bloklar[j + 1]
            s0 = (j) * boy
            Q = A[..., s0 + boy: s0 + 2 * boy, s0: s0 + boy]
            alt = -Ri @ Q @ Pi
            ust = torch.cat([Pi, torch.zeros_like(Pi)], -1)
            alt = torch.cat([alt, Ri], -1)
            yeni.append(torch.cat([ust, alt], -2))
        bloklar = yeni
        boy *= 2
    return bloklar[0]


def gdn_parcali_torch(q, k, v, g, beta, chunk: int = 64):
    """q,k: [B,H,L,dk]  v: [B,H,L,dv]  g,beta: [B,H,L]. Hepsi float32'ye çevrilir. Çıktı [B,H,L,dv]."""
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    dt = q.dtype
    pad = (chunk - L % chunk) % chunk
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    Lp = L + pad
    n = Lp // chunk
    q = q * dk ** -0.5
    v = v * beta[..., None]
    kb = k * beta[..., None]
    q, k, v, kb = (x.reshape(B, H, n, chunk, -1) for x in (q, k, v, kb))
    g = g.reshape(B, H, n, chunk).cumsum(-1)
    ust = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), 0)
    fark = g[..., :, None] - g[..., None, :]
    sonum = fark.masked_fill(ust, float("-inf")).exp()          # kesin alt üçgen, i>j: exp(g_i-g_j)
    A = (kb @ k.transpose(-1, -2)) * sonum                       # [B,H,n,C,C]
    I = torch.eye(chunk, device=A.device, dtype=A.dtype)
    T = torch.linalg.solve_triangular(I + A, I.expand_as(A), upper=False, unitriangular=True)  # (I+A)^-1
    u = T @ v                                                    # WY: düzeltilmiş değerler
    w = T @ (kb * g.exp()[..., None])
    sonum_i = (fark.masked_fill(torch.triu(ust, 1), float("-inf"))).exp()  # i>=j
    # Parçalar arası durum: S_{i+1} = M_i S_i + N_i  ->  paralel tarama (log2 n adım, döngüsüz matmul)
    gs = g[..., -1]                                                       # [B,H,n]
    kt = (k * (gs[..., None] - g).exp()[..., None]).transpose(-1, -2)     # [B,H,n,dk,C]
    I = torch.eye(dk, device=q.device, dtype=q.dtype)
    M = gs.exp()[..., None, None] * I - kt @ w                            # [B,H,n,dk,dk]
    N = kt @ u                                                            # [B,H,n,dk,dv]
    d = 1
    while d < n:   # Hillis-Steele kapsayıcı tarama: P_i = P_i ∘ P_{i-d}
        Mo = torch.cat([I.expand(B, H, d, dk, dk), M[:, :, :-d]], 2)
        No = torch.cat([N.new_zeros(B, H, d, dk, dv), N[:, :, :-d]], 2)
        M, N = M @ Mo, M @ No + N
        d *= 2
    S = torch.cat([N.new_zeros(B, H, 1, dk, dv), N[:, :, :-1]], 2)         # her parçadan ÖNCEKİ durum
    v_yeni = u - w @ S
    ic = (q @ k.transpose(-1, -2)) * sonum_i
    o = (q * g.exp()[..., None]) @ S + ic @ v_yeni
    o = o.reshape(B, H, Lp, dv)[:, :, :L]
    return o.to(dt)


def gdn_referans(q, k, v, g, beta):
    """Adım adım (yavaş) referans, test için."""
    B, H, L, dk = q.shape
    q = q.float() * dk ** -0.5
    S = q.new_zeros(B, H, dk, v.shape[-1])
    out = []
    for t in range(L):
        kt, vt, bt, at = k[:, :, t].float(), v[:, :, t].float(), beta[:, :, t].float(), g[:, :, t].float().exp()
        S = at[..., None, None] * S
        S = S - bt[..., None, None] * kt[..., :, None] * (kt[..., None, :] @ S)
        S = S + bt[..., None, None] * kt[..., :, None] * vt[..., None, :]
        out.append((q[:, :, t, None, :] @ S).squeeze(-2))
    return torch.stack(out, 2)


_FLA_KAPALI = False


@torch.compiler.disable
def gdn(q, k, v, g, beta, zorla_torch: bool = False):
    """q,k,v: [B,L,H,d]  g,beta: [B,L,H]  ->  [B,L,H,dv]"""
    global _FLA_KAPALI
    f = None if (zorla_torch or _FLA_KAPALI) else fla_var()
    if f:
        try:
            # fla: q/k/v/beta aynı tipte olmalı, g fp32 (Colab hatası 2026-12-15: "Both operands must be same dtype")
            dt = torch.bfloat16 if q.is_cuda else q.dtype
            o, _ = f(q.to(dt), k.to(dt), v.to(dt), g=g.float(), beta=beta.to(dt), use_qk_l2norm_in_kernel=False)
            return o.to(v.dtype)
        except Exception as e:   # ileri yönde fla hatası -> kalıcı olarak torch çekirdeğine geç
            _FLA_KAPALI = True
            print(f"!! fla hata verdi, torch GDN çekirdeğine geçiliyor: {e!r:.300}", flush=True)
    o = _torch_yol(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), g.transpose(1, 2), beta.transpose(1, 2))
    return o.transpose(1, 2)


_GDN_DER = None


def _torch_yol(q, k, v, g, beta):
    """Hız denemeleri (A770): EKIN_GDN_CHUNK=32/64/128, EKIN_GDN_DERLE=1 (torch.compile ile füzyon)."""
    import os
    global _GDN_DER
    c = int(os.environ.get("EKIN_GDN_CHUNK", "64"))
    if os.environ.get("EKIN_GDN_DERLE") == "1":
        if _GDN_DER is None:
            _GDN_DER = torch.compile(gdn_parcali_torch, dynamic=False)
        return _GDN_DER(q, k, v, g, beta, chunk=c)
    return gdn_parcali_torch(q, k, v, g, beta, chunk=c)
