import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class BenchmarkResult:
    mode: str
    model_id: str
    input_tokens: int
    generated_tokens: int
    load_vram_mb: float
    peak_vram_mb: float
    generation_seconds: float
    tokens_per_second: float
    use_cache: bool
    attn_implementation: str


def cuda_mb(value: int) -> float:
    return round(value / 1024 / 1024, 2)


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nao esta disponivel. Execute este laboratorio em uma GPU NVIDIA "
            "com PyTorch CUDA, bitsandbytes e, para o modo otimizado, flash-attn."
        )


def make_medical_corpus(tokenizer, target_tokens: int) -> str:
    section = """
    Capitulo clinico: insuficiencia cardiaca, diabetes mellitus tipo 2,
    hipertensao arterial sistemica, doenca renal cronica e acompanhamento
    ambulatorial. O paciente deve ser avaliado quanto a dispneia, edema,
    variacao de peso, pressao arterial, frequencia cardiaca, taxa de filtracao
    glomerular, hemoglobina glicada, albuminuria, interacoes medicamentosas e
    adesao terapeutica. A conduta inclui reconciliacao medicamentosa,
    estratificacao de risco, educacao em saude, ajuste de diureticos, revisao
    de inibidores do sistema renina angiotensina, monitoramento de potassio,
    revisao nutricional, sinais de alarme e plano de retorno. Em caso de dor
    toracica, sincope, saturacao baixa, confusao mental ou piora rapida da
    dispneia, recomenda-se encaminhamento imediato para servico de urgencia.
    """
    chunks = []
    token_count = 0
    chapter = 1

    while token_count < target_tokens:
        chunks.append(f"\n\n[Manual medico recuperado - capitulo {chapter}]\n{section}")
        chapter += 1

        if chapter % 10 == 0:
            token_count = len(
                tokenizer("\n".join(chunks), add_special_tokens=False).input_ids
            )

    return "\n".join(chunks)


def load_quantized_model(model_id: str, attn_implementation: str | None):
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    kwargs = {
        "quantization_config": quant_config,
        "device_map": "auto",
        "torch_dtype": torch.float16,
    }

    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)


def load_quantized_model_with_fallback(model_id: str, preferred_attention: str):
    try:
        model = load_quantized_model(model_id, preferred_attention)
        return model, preferred_attention
    except Exception as exc:
        if preferred_attention != "flash_attention_2":
            raise

        print(
            "\nAviso: FlashAttention-2 nao carregou neste ambiente. "
            "Usando attn_implementation='sdpa' como fallback compativel.\n"
            f"Motivo original: {exc}\n"
        )

        model = load_quantized_model(model_id, "sdpa")
        return model, "sdpa"


def run_generation(
    model_id: str,
    mode: str,
    target_tokens: int,
    max_new_tokens: int,
    output_dir: Path,
) -> BenchmarkResult:
    require_cuda()

    use_cache = mode == "optimized"
    preferred_attention = "flash_attention_2" if mode == "optimized" else "eager"

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, attn_implementation = load_quantized_model_with_fallback(
        model_id, preferred_attention
    )

    model.eval()
    model.config.use_cache = use_cache

    load_vram_mb = cuda_mb(torch.cuda.memory_allocated())

    rag_context = make_medical_corpus(tokenizer, target_tokens)

    prompt = (
        "Voce e um assistente clinico. Leia os capitulos medicos recuperados "
        "por RAG e gere um resumo clinico objetivo com achados, riscos e "
        "condutas.\n\n"
        f"{rag_context}\n\nResumo clinico:"
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=False)
    input_tokens = int(inputs.input_ids.shape[-1])
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=use_cache,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()

    generation_seconds = round(time.perf_counter() - start, 3)

    generated_tokens = int(outputs.shape[-1] - inputs["input_ids"].shape[-1])
    peak_vram_mb = cuda_mb(torch.cuda.max_memory_allocated())
    tokens_per_second = round(generated_tokens / generation_seconds, 3)

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / f"resumo_{mode}.txt").write_text(
        decoded[-4000:],
        encoding="utf-8",
    )

    return BenchmarkResult(
        mode=mode,
        model_id=model_id,
        input_tokens=input_tokens,
        generated_tokens=generated_tokens,
        load_vram_mb=load_vram_mb,
        peak_vram_mb=peak_vram_mb,
        generation_seconds=generation_seconds,
        tokens_per_second=tokens_per_second,
        use_cache=use_cache,
        attn_implementation=attn_implementation,
    )


def update_results_file(results: list[BenchmarkResult], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = [asdict(result) for result in results]

    (output_dir / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Laboratorio 10: RAG + QLoRA + KV Cache + FlashAttention-2"
    )

    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=["baseline", "optimized", "both"], default="both")
    parser.add_argument("--target-tokens", type=int, default=12000)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modes = ["baseline", "optimized"] if args.mode == "both" else [args.mode]

    results = []

    for mode in modes:
        print(f"\nExecutando modo: {mode}", flush=True)

        result = run_generation(
            model_id=args.model_id,
            mode=mode,
            target_tokens=args.target_tokens,
            max_new_tokens=args.max_new_tokens,
            output_dir=args.output_dir,
        )

        print(json.dumps(asdict(result), indent=2, ensure_ascii=False), flush=True)
        results.append(result)

    update_results_file(results, args.output_dir)

    print(
        f"\nResultados salvos em: {args.output_dir / 'benchmark_results.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()