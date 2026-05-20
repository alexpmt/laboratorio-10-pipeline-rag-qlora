# LABORATORIO 10: O Pipeline Definitivo

Partes deste laboratorio foram geradas/complementadas com IA, revisadas e validadas por [Seu Nome].

## Objetivo

Este laboratorio implementa um pipeline de inferencia para um cenario de RAG massivo, no qual um contexto medico ficticio de aproximadamente 10.000 a 15.000 tokens e enviado para um modelo gerador auto-regressivo carregado com quantizacao de 4 bits. O objetivo e comparar o gargalo do Transformer tradicional sem KV Cache com uma versao otimizada usando QLoRA, KV Cache e FlashAttention-2.

## Arquivos

- `benchmark_lab10.py`: script principal do benchmark.
- `requirements.txt`: dependencias Python.
- `outputs/benchmark_results.json`: arquivo gerado automaticamente com as metricas.
- `outputs/resumo_baseline.txt` e `outputs/resumo_optimized.txt`: amostras de saida geradas pelo modelo.

## Ambiente recomendado

Execute em uma maquina com GPU NVIDIA, CUDA, PyTorch com suporte a CUDA, `bitsandbytes` e `flash-attn`. O modelo padrao e `Qwen/Qwen2.5-1.5B-Instruct`, escolhido por ter janela de contexto longa o bastante para simular 12.000 tokens. Caso o ambiente possua acesso e VRAM suficiente, o parametro `--model-id` pode ser trocado por um modelo Llama-3/Instruct de janela longa.

```bash
pip install -r requirements.txt
```

Em algumas GPUs, a instalacao do `flash-attn` precisa ser feita de acordo com a versao local de CUDA, PyTorch e sistema operacional. Se a instalacao padrao falhar, consulte a documentacao oficial do pacote e instale o wheel compativel.

## Como executar

Executar os dois cenarios:

```bash
python benchmark_lab10.py --mode both --target-tokens 12000 --max-new-tokens 100
```

Executar apenas o baseline sem cache:

```bash
python benchmark_lab10.py --mode baseline --target-tokens 12000 --max-new-tokens 100
```

Executar apenas a versao otimizada:

```bash
python benchmark_lab10.py --mode optimized --target-tokens 12000 --max-new-tokens 100
```

## Metricas de benchmark

Preencha a tabela abaixo com os valores produzidos em `outputs/benchmark_results.json` apos executar o experimento na GPU.

| Cenario | Modelo | Tokens de entrada | Tokens gerados | VRAM ao carregar modelo (MB) | Pico VRAM geracao (MB) | Tempo geracao (s) | Tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline sem KV Cache | A preencher | A preencher | 100 | A preencher | A preencher | A preencher | A preencher |
| Otimizado com KV Cache + FlashAttention-2 | A preencher | A preencher | 100 | A preencher | A preencher | A preencher | A preencher |

## Parecer tecnico

A combinacao de QLoRA, KV Cache e FlashAttention-2 salva o Transformer tradicional do colapso de VRAM porque cada tecnica atua em uma parte diferente do problema. A quantizacao em 4 bits reduz drasticamente o custo fixo de carregar os pesos do modelo, permitindo que a GPU reserve mais memoria para o prompt, os estados intermediarios e a geracao. O KV Cache evita recalcular, a cada novo token, as chaves e valores de todos os tokens anteriores do contexto; com isso, a decodificacao deixa de repetir trabalho redundante e passa a reutilizar os tensores ja computados. O FlashAttention-2 complementa essa otimizacao ao executar a atencao de forma hardware-aware, usando melhor a hierarquia de memoria da GPU e reduzindo leituras e escritas desnecessarias na memoria global. Na pratica, o pipeline passa de uma inferencia que desperdicava VRAM e tempo para uma inferencia muito mais compativel com um cenario de producao.

Mesmo assim, se o cliente exigisse processar 2 milhoes de tokens em vez de 15.000, FlashAttention-2 nao resolveria o problema arquitetural de fundo. Ele torna o Self-Attention muito mais eficiente, mas a atencao ainda precisa relacionar tokens dentro de uma sequencia gigantesca, e o custo total continua crescendo de maneira proibitiva para contextos extremos. Nesse regime, a industria tende a buscar arquiteturas alternativas como State Space Models, incluindo Mamba, porque elas modelam dependencias sequenciais com memoria efetivamente constante durante a inferencia, isto e, complexidade de memoria O(1) em relacao ao comprimento da sequencia. Para um contexto de milhoes de tokens, essa mudanca nao e apenas uma melhoria de implementacao: e uma troca de paradigma necessaria para manter latencia, custo e consumo de memoria sob controle.

## Versionamento

Para atender ao contrato de entrega, inicialize o repositorio, faca o commit final e crie a tag obrigatoria:

```bash
git init
git add .
git commit -m "Entrega laboratorio 10"
git tag v1.0
```

Depois, publique o repositorio no GitHub e envie o link na plataforma iCEV Digital.
