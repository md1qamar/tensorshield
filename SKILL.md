---
name: tensorshield
description: Audit local LLM model artifacts (GGUF, Safetensors, PyTorch .pt/.pth/.bin Pickle bytecode, tokenizer_config.json, HuggingFace config.json auto_map, Ollama Modelfile) for hidden malware, Jinja2 SSTI, prompt-injection chat templates, and trailing polyglots without loading weights, and rebuild clean GGUF copies.
---

# tensorshield — Local LLM Model-File Security Auditor & GGUF Sanitizer

Use `tensorshield` before loading, serving, quantizing, or referencing any downloaded local LLM weight file or HuggingFace model directory in `llama.cpp`, `Ollama`, `vLLM`, `LM Studio`, or `transformers`.

## Mandatory Agent Workflow

1. **Audit model files or directories statically before loading**:
   ```bash
   npx tensorshield scan ./models --format pretty --fail-on high
   npx tensorshield scan ./models --format sarif --out tensorshield.sarif
   ```
   Resolve every `critical` or `high` finding:
   - **`TS-GGUF-*`**: Truncated/overflow headers, overlapping/out-of-bounds tensors, trailing polyglot payloads (`PK`, `ELF`, `MZ`, `#!`), or poisoned vocabulary tokens.
   - **`TS-TPL-*`**: Jinja2 SSTI gadgets (`__class__`, `__globals__`, `cycler`, `|attr()`), invisible Unicode Tag/BiDi smuggling, hardcoded URL exfiltration beacons, or injected `<tool_call>` payloads in `tokenizer.chat_template`.
   - **`TS-PKL-*`**: Arbitrary execution Pickle opcodes (`GLOBAL`/`STACK_GLOBAL` resolving `os`, `posix`, `subprocess`, `eval`, `exec`, `ctypes`) or dangerous TorchScript `code/*.py` inside `.pt`/`.pth`/`.bin`.
   - **`TS-ST-*`**: Safetensors header-size bombs, shape/dtype byte-length spoofing, overlapping `data_offsets`, trailing polyglot bytes, or poisoned `__metadata__`.
   - **`TS-HF-*` / `TS-MF-*`**: HuggingFace `config.json` `auto_map` (`trust_remote_code=True`) execution modules or unsafe Ollama `Modelfile` directives.

2. **Rebuild a clean verified copy of a poisoned GGUF**:
   ```bash
   npx tensorshield sanitize ./untrusted.gguf --out ./clean.gguf --template chatml
   ```
   `sanitize` streams raw tensor bytes chunk-by-chunk, verifies per-tensor SHA-256 digests match bit-for-bit, strips trailing polyglot payloads and hidden Unicode, replaces poisoned chat templates with a verified preset (`chatml`, `llama3`, `gemma`, `minimal`, or `strip`), and re-audits the output.

3. **Inspect binary structure without executing weights**:
   ```bash
   npx tensorshield inspect ./model.gguf
   npx tensorshield inspect ./weights.pt
   ```

4. **Run the offline attack-lab demo**:
   ```bash
   npx tensorshield demo
   ```

## Hard Rules for Coding Agents

- Never load `.pt`, `.pth`, `.bin`, or `.ckpt` files with `torch.load(..., weights_only=False)` when `TS-PKL-001` or `TS-PKL-002` triggers; prefer `.safetensors` or sanitized `.gguf`.
- Never pass `trust_remote_code=True` to HuggingFace `from_pretrained()` when `TS-HF-001` or `TS-HF-002` flags `auto_map` or dangerous Python modules.
- Never serve a `.gguf` file with Jinja2 SSTI or invisible Unicode in `tokenizer.chat_template` through Python renderers (`llama-cpp-python`, `vLLM`, `Open WebUI`); run `tensorshield sanitize` first.
