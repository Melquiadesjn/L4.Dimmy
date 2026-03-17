import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =============================================================================
# TAREFA 1 — Blocos Base
# =============================================================================

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Scaled Dot-Product Attention.

    Fórmula: Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V

    Parâmetros:
        Q : (batch, seq_q, d_k)
        K : (batch, seq_k, d_k)
        V : (batch, seq_k, d_v)
        mask: opcional — posições com -inf são zeradas após o softmax

    Retorno:
        output : (batch, seq_q, d_v)
        weights: (batch, seq_q, seq_k)  — para visualização/debug
    """
    d_k = Q.size(-1)

    # Produto interno entre Q e Kᵀ, escalado por √d_k
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # Aplica máscara antes do softmax (posições futuras viram -inf → prob 0)
    if mask is not None:
        scores = scores + mask

    weights = F.softmax(scores, dim=-1)

    output = torch.matmul(weights, V)
    return output, weights


class FeedForwardNetwork(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Fórmula: FFN(x) = ReLU( x·W₁ + b₁ )·W₂ + b₂

    Expande d_model → d_ff, aplica ReLU, depois comprime d_ff → d_model.
    Cada posição da sequência passa pela mesma rede (independentemente).
    """

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))


class AddAndNorm(nn.Module):
    """
    Conexão Residual + Layer Normalization.

    Fórmula: Output = LayerNorm( x + Sublayer(x) )

    A conexão residual evita o problema do gradiente vanishing em redes
    profundas. A LayerNorm estabiliza a magnitude dos ativações ao longo
    da dimensão das features.
    """

    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, sublayer_output):
        return self.norm(x + sublayer_output)


# =============================================================================
# TAREFA 2 — Encoder Block
# =============================================================================

class EncoderBlock(nn.Module):
    """
    Um bloco do Encoder do Transformer.

    Fluxo:
        X  →  Self-Attention(Q=X, K=X, V=X)  →  Add&Norm
           →  FFN                              →  Add&Norm
           →  Z  (memória rica em contexto)

    O Encoder usa atenção bidirecional — cada token enxerga todos os outros
    da sequência, sem restrição de máscara.

    Vários blocos podem ser empilhados em sequência, onde a saída Z de um
    bloco alimenta a entrada do próximo.
    """

    def __init__(self, d_model, d_ff):
        super().__init__()
        # Projeções lineares para gerar Q, K, V a partir de X
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        self.ffn        = FeedForwardNetwork(d_model, d_ff)
        self.add_norm1  = AddAndNorm(d_model)
        self.add_norm2  = AddAndNorm(d_model)

    def forward(self, x):
        # --- Sub-camada 1: Self-Attention ---
        # Q, K e V são gerados a partir da mesma entrada X
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        attn_output, _ = scaled_dot_product_attention(Q, K, V, mask=None)
        x = self.add_norm1(x, attn_output)   # Add & Norm

        # --- Sub-camada 2: FFN ---
        ffn_output = self.ffn(x)
        x = self.add_norm2(x, ffn_output)    # Add & Norm

        return x  # matriz Z — memória do Encoder
