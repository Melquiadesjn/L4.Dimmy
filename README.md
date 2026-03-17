# Laboratório 04 — O Transformer Completo "From Scratch"

> Partes geradas/complementadas com IA, revisadas por [Seu Nome]

## Ferramentas utilizadas

- **Claude Code** (Anthropic) — utilizado como assistente de desenvolvimento para auxiliar na estruturação dos blocos do Transformer, revisão da lógica matemática e organização do código. Todo o conteúdo foi revisado e validado pelo aluno.

> *"A IA foi usada como ferramenta de apoio, não como substituta do entendimento."*

## Objetivo

Construir a arquitetura completa **Encoder-Decoder** de um Transformer e realizar
uma inferência de tradução fim-a-fim usando uma sequência de brinquedo (*toy sequence*).

---

## Documentação da Lógica Matemática

### 1. Scaled Dot-Product Attention

A atenção é o mecanismo central do Transformer. Dado um conjunto de queries **Q**,
keys **K** e values **V**, o objetivo é descobrir "o quanto cada posição deve
prestar atenção nas outras".

A fórmula é:

```
Attention(Q, K, V) = softmax( Q · Kᵀ / √d_k ) · V
```

**Por que dividir por √d_k?**
O produto interno `Q · Kᵀ` cresce em magnitude conforme `d_k` aumenta. Isso empurra
o softmax para regiões de gradiente quase zero, dificultando o aprendizado. Dividir
por √d_k mantém a variância estável (próxima de 1), independente da dimensão.

**A máscara (mask):**
Antes do softmax, posições que não devem ser "vistas" recebem o valor `-∞` (na
prática, `-1e9`). Depois do softmax, `e^(-∞) ≈ 0`, zerando efetivamente aquelas
posições no vetor de atenção.

### 2. Position-wise Feed-Forward Network (FFN)

Após a atenção, cada posição passa individualmente por duas camadas lineares:

```
FFN(x) = ReLU( x · W₁ + b₁ ) · W₂ + b₂
```

- A primeira camada **expande** a dimensão: `d_model → d_ff` (ex: 512 → 2048).
- A ReLU introduz não-linearidade, permitindo ao modelo aprender representações
  mais complexas.
- A segunda camada **comprime** de volta: `d_ff → d_model`.

### 3. Add & Norm (Conexão Residual + Layer Normalization)

```
Output = LayerNorm( x + Sublayer(x) )
```

**Conexão residual (`x + Sublayer(x)`):**
Inspirada nas ResNets, ela permite que o gradiente flua diretamente pelas camadas
durante o backpropagation, evitando o problema do gradiente vanishing em redes
profundas.

**Layer Normalization:**
Normaliza os valores ao longo da dimensão das features (e não do batch), tornando
o treinamento mais estável. Para cada vetor `x` de tamanho `d_model`:

```
LayerNorm(x) = γ · (x - μ) / (σ + ε) + β
```

onde `μ` e `σ` são a média e desvio padrão da amostra, e `γ`, `β` são parâmetros
aprendíveis.

### 4. Encoder Block

O Encoder lê a sequência de entrada **bidirecionalmente** — cada token pode prestar
atenção em todos os outros. O fluxo é:

```
Z₁ = LayerNorm( X  + SelfAttention(X, X, X, mask=None) )
Z₂ = LayerNorm( Z₁ + FFN(Z₁) )
```

A saída `Z₂` é a **memória rica em contexto** (matriz `Z`) que será usada pelo Decoder.

### 5. Decoder Block

O Decoder gera tokens **auto-regressivamente** — um de cada vez — com duas restrições:

1. **Masked Self-Attention:** o token na posição `t` só pode ver posições `≤ t`
   (máscara causal triangular inferior). Isso evita "trapacear" olhando o futuro.

2. **Cross-Attention:** após a self-attention mascarada, o Decoder usa sua saída
   como **Q** e a memória do Encoder como **K** e **V**. Assim ele "pergunta" ao
   Encoder o que é relevante para a geração atual.

Fluxo completo:

```
Y₁ = LayerNorm( Y  + MaskedSelfAttention(Y, Y, Y, causal_mask) )
Y₂ = LayerNorm( Y₁ + CrossAttention(Q=Y₁, K=Z, V=Z, mask=None) )
Y₃ = LayerNorm( Y₂ + FFN(Y₂) )
logits = Linear(Y₃)          # projeta d_model → vocab_size
probs  = Softmax(logits)
```

### 6. Máscara Causal (Causal Mask)

Para uma sequência de comprimento `T`, a máscara causal é uma matriz triangular
inferior de zeros com `-∞` acima da diagonal:

```
mask[i][j] = 0    se j ≤ i
mask[i][j] = -∞   se j > i
```

Isso garante que `Attention(i, j) = 0` quando `j > i`, preservando a
autoregressividade.

### 7. Loop Auto-regressivo de Inferência

```
decoder_input = [<START>]

while True:
    probs = model(encoder_input, decoder_input)
    next_token = argmax(probs[-1])       # pega o token mais provável da última posição
    decoder_input.append(next_token)
    if next_token == <EOS>:
        break
```

A cada iteração o Decoder recebe **toda a sequência já gerada** + o novo token,
gerando apenas o próximo. O processo para quando o modelo emite `<EOS>`.

---

## Estrutura do Projeto

```
Lab.Dimmy/
├── README.md
└── transformer.py   # implementação completa
```

## Como Executar

```bash
pip install torch numpy
python transformer.py
```
