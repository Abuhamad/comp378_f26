# Additional Lesson — Quantizing a Small LLM on a Colab GPU

## Abstract

Every lesson so far has talked about model weights as an abstract thing an attacker steals, perturbs, or protects. This exploration makes them concrete: a weight is just a number, stored in some number of bits, and how many bits you spend on it is a dial you can turn. We load a small, fully open language model, run it at full 32-bit precision, then quantize it down to 16, 8, and 4 bits per parameter, and measure what actually changes: how much GPU memory the model occupies, how fast it generates text, and whether its answers to the same question still make sense. The lab uses one quantization library (`bitsandbytes`, loaded through Hugging Face `transformers`) end to end; these notes also cover the other quantization methods you'll run into in the wild, and the actual places you go to download an open LLM in the first place. No lecture content depends on this notebook, and nothing here is graded — it is here because watching a model keep talking sense after losing most of its bits, and watching 8-bit quantization turn out *slower* than 4-bit on a real GPU, is genuinely fun and genuinely useful to have seen once.

## Objectives

- Load a small, non-gated LLM onto a GPU runtime without needing a Hugging Face account, token, or license click-through.
- Measure GPU memory footprint and generation speed (tokens/second) for the same model at fp32, fp16, int8, and int4.
- Compare the model's actual text output across all four precisions on an identical prompt.
- Name the other common quantization methods beyond `bitsandbytes` and understand what distinguishes them.
- Know the actual, current places to find and download an open LLM (and its pre-quantized versions) outside of this one notebook's hardcoded `MODEL_NAME`.

## Content

### Why quantization is a dial, not a switch

A neural network's weights are ordinary floating-point numbers. The default storage format in most training pipelines is 32-bit floating point (fp32): 4 bytes per weight. A 1.5-billion-parameter model stored at fp32 therefore needs roughly $1.5 \times 10^9 \times 4 \text{ bytes} \approx 6\text{ GB}$ just to hold the weights, before any memory for activations, the KV cache, or anything else. Halving the precision to 16-bit floating point (fp16 or bf16) halves that to about 3 GB, with — for most models and most tasks — very little change to the model's actual outputs.

Going below 16 bits per weight is no longer "shrink the floating-point format"; it's quantization — mapping a continuous range of floating-point weight values onto a small, discrete set of integers (256 levels for int8, just 16 levels for int4), plus a per-block scale factor used to convert back to an approximate floating-point value at compute time. This is a lossy transformation. The question the lab asks empirically is simply: how much does that loss matter, for a model this size, on a prompt like the one we chose?

### What the lab actually measured

Running `lab.ipynb` on a free Colab T4 GPU produced this table (your numbers will differ by hardware and by library version, but the *shape* of the result is the interesting part):

| precision | memory (MB) | load time (s) | generation time (s) | tokens/sec |
|---|---|---|---|---|
| fp32 | 6175 | 4.6 | 3.71 | 12.9 |
| fp16 | 3088 | 2.8 | 1.78 | 26.9 |
| int8 | 1835 | 6.9 | **34.0** | **1.6** |
| int4 | 1238 | 2.2 | 5.17 | 10.2 |

Two things are worth stopping on:

- **Memory shrank at every step, but only the fp32 → fp16 step actually halved.** fp32 to fp16 (6175 → 3088 MB) is almost exactly half, because that step is a pure dtype change (4 bytes/weight → 2 bytes/weight) with nothing else going on. fp16 to int8 (3088 → 1835 MB) only drops to about 59% of the previous value, and int8 to int4 (1835 → 1238 MB) only drops to about 68% — both well short of the "half again" you'd get from bits-per-weight alone. The gap is fixed overhead (CUDA context, activations, the attention cache, and a few layers `bitsandbytes` keeps in higher precision) that does not shrink just because the quantized weights did, and that overhead is a *larger fraction* of a *smaller* total at each step — which is exactly why the drops get smaller instead of staying at a clean 50%.
- **int8 was dramatically slower than int4 — about 6 times slower, and slower than fp32 too.** This is not a bug in the notebook; it is a real, well-known property of `bitsandbytes`' LLM.int8() scheme on consumer/inference GPUs like the T4. int8 mode splits each matrix multiply into a bulk 8-bit path plus a separate fp16 path for a small number of "outlier" feature dimensions that int8 cannot represent accurately, and that mixed-precision decomposition carries real overhead that does not pay for itself on every GPU generation. The lab's int4 cell only sets `load_in_4bit=True` and a compute dtype, without naming a `bnb_4bit_quant_type`, so it runs on `bitsandbytes`' *default* 4-bit scheme, **FP4** (a 4-bit floating-point format) — not NF4, the distribution-aware scheme QLoRA introduces (covered below), which only kicks in if you explicitly pass `bnb_4bit_quant_type="nf4"`. FP4's dequantize-then-matmul path is simpler than int8's outlier-split path, which is why it ran faster here despite storing fewer bits per weight. The lesson is not "4-bit beats 8-bit in general" — it's that **quantization's speed effect is method- and hardware-specific, and has to be measured, not assumed**, which is exactly why this lab has you measure it instead of reading the claim in a table like this one.

The four responses to the identical prompt stayed close in both length and correctness across all four precisions — fp32 and fp16 were word-for-word identical here, and int8/int4 only reworded a clause or two while staying factually fine. For a 1.5B model on a simple factual prompt, the quality cost of quantization was close to invisible.

### Other ways to quantize a model

`bitsandbytes` is popular because it needs zero setup — pass a `BitsAndBytesConfig` and `from_pretrained` does the rest, with no separate calibration step. That convenience is also its main limitation: it quantizes on the fly, every time the model loads, and (as the table above shows) its on-the-fly dequantization path is not always the fastest option. Several other methods trade that "zero setup" convenience for better speed, better accuracy at a given bit-width, or a different deployment target:

| Method | How it works | What it's good for |
|---|---|---|
| **GPTQ** | Quantizes weights layer by layer *ahead of time*, using a small calibration dataset and an approximate second-order (Hessian) correction to pick quantized values that minimize the error that choice introduces downstream. | Pre-quantized checkpoints you download already in 4-bit form; paired with fast custom kernels (e.g., ExLlama/ExLlamaV2), often faster at inference than quantizing on the fly. |
| **AWQ** (Activation-aware Weight Quantization) | Looks at *activation* magnitudes during a calibration pass to find which weight channels matter most ("salient" channels), then protects exactly those from quantization error with a per-channel scale. | Often preserves accuracy better than GPTQ at the same 4-bit width, with its own fast inference kernels (`autoawq`). |
| **GGUF** (the llama.cpp format) | A single-file format bundling quantized weights, tokenizer, and metadata together, with a whole family of "k-quant" levels (`Q2_K` through `Q8_0`; `Q4_K_M` is the common default). | CPU inference (and partial GPU offload) via `llama.cpp` — this is the format Ollama, LM Studio, and koboldcpp all use under the hood, and the dominant way people run LLMs on a laptop with no GPU at all. |
| **HQQ** (Half-Quadratic Quantization) | Solves a direct optimization problem on the weights themselves — no calibration dataset, no forward passes needed — making it very fast to quantize a model the moment it's downloaded. | Quick experimentation at very low bit-widths (down to 2-bit), when you don't have (or don't want to build) a calibration set. |
| **SmoothQuant** | Migrates the *difficulty* of quantization from activations to weights via a per-channel smoothing factor, so that activations — not just weights — can be quantized to int8 accurately. | Deployment stacks that need both weights *and* activations in int8 (most of the methods above only quantize the weights and leave activations in fp16). |
| **QLoRA** | Quantizes a frozen base model to 4-bit **NF4** (NormalFloat4 — a distribution-aware scheme tuned for roughly-normally-distributed weights) and then fine-tunes small LoRA adapters on top of it. `bitsandbytes` supports NF4, but only if you explicitly pass `bnb_4bit_quant_type="nf4"` — left unset, as in this lab's int4 cell, it defaults to the plainer FP4 scheme instead. | This is a **training-time** memory-reduction trick, not an inference-serving method — it's how you fine-tune a model too big to fit in GPU memory at fp16, not how you serve one faster. Worth knowing it's solving a different problem than the other rows here. |
| **FP8** | A native 8-bit floating-point format (not an integer scheme), run directly on hardware that supports it rather than emulated via dequantize-then-compute. | NVIDIA Hopper (H100) and newer GPUs with Transformer Engine support — close to fp16 quality at half the memory, with hardware-native speed instead of `bitsandbytes`-style overhead; not available on a free-tier Colab T4. |
| **ONNX Runtime / TensorRT-LLM quantization** | Exports the model to a serving-oriented format (ONNX, or a compiled TensorRT engine) and applies INT8/FP8 calibration as part of that export. | Production inference servers (e.g., NVIDIA Triton), not quick notebook experiments — the audience is deployment engineers, not researchers iterating in Colab. |

### Where to actually find and download an LLM

This lab hardcodes `MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"`, but that string is just a path on the **Hugging Face Hub**, the default place almost everyone starts:

- **Hugging Face Hub** (<https://huggingface.co/models>) — the primary catalog. Every model has a card describing its license, whether it's gated (needs a login + token, as some Llama and Gemma checkpoints do), and a "Files and versions" tab listing every file, including community-contributed GPTQ/AWQ/GGUF re-quantizations of the same model, usually uploaded within days of the original release. Many model cards also have a "Spaces" demo you can try in-browser before downloading anything.
- **Ollama's model library** (<https://ollama.com/library>) — a curated catalog of models already packaged as GGUF, pulled with one command (`ollama pull qwen2.5:1.5b`) and run entirely locally, with no Python, no `transformers`, and no GPU required. This is the easiest path if the goal is "run an LLM on my laptop" rather than "experiment with quantization code."
- **GGUF re-quantizers on Hugging Face** — search the `GGUF` tag on the Hub. This is where `llama.cpp`, LM Studio, and koboldcpp users actually get their files; a popular new model typically has GGUF versions at every quant level within a day or two of release.
- **ModelScope** (<https://modelscope.cn>) — an alternative hub, especially relevant for Chinese-origin model families (Qwen's own team publishes here too); useful as a mirror if Hugging Face is slow or blocked on a given network.
- **Kaggle Models** (<https://www.kaggle.com/models>) — another hosting option, with tight integration into Kaggle's own free-GPU notebooks.
- **NVIDIA NGC Catalog** (<https://catalog.ngc.nvidia.com>) — enterprise-oriented, hosts NVIDIA's own pre-compiled TensorRT-LLM engines of popular models, aimed at production deployment on NVIDIA hardware rather than quick experimentation.
- **LM Studio** and similar desktop apps — provide a searchable in-app model browser (pulling from Hugging Face under the hood) so you can discover and download a GGUF model without touching a terminal at all.

### Why this lab avoids gated models

Several popular small models (some Llama and Gemma checkpoints, for example) require accepting a license on the Hugging Face website and authenticating with a personal access token before they can be downloaded. That is a reasonable thing for a model's authors to ask, but it adds friction that has nothing to do with quantization, so this lab deliberately uses a model family that is openly licensed with no login wall at all, and the notebook never calls `huggingface_hub.login()` or reads an `HF_TOKEN` anywhere.

## Lab

See [lab.ipynb](./lab.ipynb). The lab loads a small Qwen2.5 instruction-tuned model at 32-bit, 16-bit, 8-bit, and 4-bit precision in turn (using `bitsandbytes` via `transformers`), measures GPU memory and generation speed at each precision, prints the model's response to the same prompt every time, and plots the memory/speed trends across all four.

## Summary

Model weights are just numbers in some number of bits, and that number of bits is a dial, not a fixed property of the model. Dropping from 32-bit to 16-bit is nearly free. Dropping further trades real GPU memory (and, this run showed, not necessarily a speed win — int8 was the slowest setting, not the fastest) for a small, often barely visible amount of quality loss on a model this size. `bitsandbytes` is the easiest way to quantize on the fly with zero setup, but GPTQ, AWQ, GGUF, HQQ, SmoothQuant, and FP8 each trade that convenience for better speed, better accuracy, or a different deployment target, and QLoRA uses the same 4-bit idea to solve a completely different problem (fine-tuning, not serving). The Hugging Face Hub is the default place to find a model and its pre-quantized variants, with Ollama, GGUF community repos, ModelScope, Kaggle Models, and NVIDIA NGC as the other real, current places people actually go.

## Useful References and Resources

- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale." NeurIPS. Introduces the int8 quantization scheme used by `bitsandbytes`, including the outlier-decomposition mechanism behind this lab's slow int8 result.
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs." NeurIPS. Introduces the NF4 4-bit scheme named in the "other methods" table above (this lab's own int4 cell runs on `bitsandbytes`' default FP4 scheme instead, since it never sets `bnb_4bit_quant_type`), and the LoRA fine-tuning method.
- Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2023). "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." ICLR.
- Lin, J., Tang, J., Tang, H., et al. (2024). "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration." MLSys.
- Xiao, G., Lin, J., Seznec, M., et al. (2023). "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models." ICML.
- Badri, H., Shaji, A. (2023). "Half-Quadratic Quantization of Large Machine Learning Models" (HQQ). <https://mobiusml.github.io/hqq_blog/>
- `llama.cpp` / GGUF format documentation: <https://github.com/ggml-org/llama.cpp>
- Hugging Face `bitsandbytes` integration docs: <https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes>
- Hugging Face quantization overview (covers GPTQ, AWQ, HQQ, and more in one place): <https://huggingface.co/docs/transformers/main/en/quantization/overview>
- Ollama model library: <https://ollama.com/library>
- Qwen2.5 model card and technical report: <https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct>
