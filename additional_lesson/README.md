# Additional Lesson — Quantizing a Small LLM on a Colab GPU

Not a graded lesson — just a short, hands-on side trip. Load a small, fully open language model on a free Colab GPU, ask it the same question four times, and watch what happens to its memory footprint, speed, and answers as you squeeze its weights from 32 bits down to 4 bits per parameter.

Objectives:

- Load a small, non-gated LLM (no Hugging Face token required) onto a Colab GPU.
- Run the identical prompt through the model at 32-bit, 16-bit, 8-bit, and 4-bit precision.
- Compare memory footprint, generation speed, and response quality across all four precisions.
- Recognize that other quantization methods (GPTQ, AWQ, GGUF, HQQ, ...) exist, and know where to actually find and download open LLMs.

## Main Concepts

- Floating-point vs. quantized model weights (fp32, fp16/bf16, int8, int4)
- The memory/speed/quality trade-off of post-training quantization
- Loading quantized models in Hugging Face `transformers` via `bitsandbytes`
- Alternative quantization methods: GPTQ, AWQ, GGUF (llama.cpp), HQQ, SmoothQuant, QLoRA, FP8
- Where open LLMs and their pre-quantized versions actually live: Hugging Face Hub, Ollama, GGUF repositories, ModelScope, Kaggle Models, NVIDIA NGC

## Learning Outcomes

- Student can load and run a small open LLM on a GPU runtime (e.g., Google Colab).
- Student can quantize the same model to 16-, 8-, and 4-bit precision and measure the resulting memory and speed differences.
- Student can describe, from direct observation rather than from a textbook claim, how much (or how little) generation quality changes as precision drops — and why 8-bit is not always faster than 4-bit in practice.
- Student can name at least three quantization methods besides `bitsandbytes` and knows where to go looking for an open LLM (and its quantized variants) to download.
