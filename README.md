# edit-batch

Batch image processing with [FLUX.2 klein 9B Q4_K_M GGUF](https://huggingface.co/unsloth/FLUX.2-klein-9B-GGUF), [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein), [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), [HiDream-O1-Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image), [Boogu-Image-0.1-Edit](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit), [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), or [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) including the uncensored models when available using both sd.cpp and transformers with hardware detection.

Run the same prompt across many images with dynamic prompting, static and dynamic reference images, support for multiple generations and step count modification along with multiple text encoders and loras. Optionally use FLUX.3 Image Klein, HiDream-O1-Image, Boogu-Image-0.1-Edit, Qwen-Image-2.1, or Ideogram 4.6 dev as the backend model.

Repos, GGUFs, and other dependencies are cached under `~/.cache/flux-batch/`.

A second, simpler entrypoint — **`flux-batch`** — runs FLUX.2 [klein] or **BRIA Fibo 2.0** (GGUF) with a single prompt across a batch; see [BRIA Fibo 2.0 Mode](#bria-fibo-20-mode-flux-batch).

### Installation

```bash
uv pip install -r pyproject.toml          # or: pip install -r requirements.txt
```

This covers every backend. The diffusers dependency is the **git main build**, not a pip release: Qwen-Image-2.1 (`--model qwen-image-2.1`), FLUX.3 Image Klein (`--model flux3`), Ideogram 4.6 dev (`--model ideogram`) and the fibo2 models need `QwenImage21Pipeline` / `Flux3Transformer2DModel` / `Ideogram46Pipeline` / `BriaFibo2Pipeline`, and `Ideogram46Pipeline` is not in any pip release yet (the newest, 0.43.0, has BriaFibo2 but not Ideogram46). `transformers>=5.18` is pinned for the same reason.

**`flash-attn` is optional** and excluded from the base install. It builds from source (no prebuilt wheel covers this platform) and needs a CUDA toolkit (`nvcc`); it is also missing torch from its own build env, so the isolated build fails without one. No backend imports or requires it — attention falls back automatically — so only install it on a machine with the CUDA toolkit where you want the flash kernels:

```bash
uv pip install -e ".[attn]"
```

- Output directory (`-o`) is created automatically if it doesn't exist.
- The prompt file is reread at each image, so you can modify it mid-batch.
- The ref file (`-rf`) is also reread on each iteration — changes are detected by content comparison, and images are only reloaded when the file actually changes.

```
edit-batch -i "*.jpg" -o new/ -p prompt.txt
```


- The prompt file can contain multiple lines. Each line generates a separate image per input, cycling through prompts sequentially. Lines starting with `#` are skipped as comments.
- When multiple prompt lines are present, `--count` is automatically overridden to match the number of lines.

**Inline reference images (`ref:<path>`):**

Prompt lines can embed reference image paths directly using `ref:<path>` syntax. These are extracted, loaded as reference images, and removed from the prompt text before it reaches the model. This composes with `-r` and `-rf` — all sources contribute to the reference pool.

```
# prompt.txt
Make the character wear the outfit ref:/tmp/hat.png ref:/tmp/jacket.png
Put the ball on the table ref:/tmp/ball.png
```

```bash
# No -r needed — refs are embedded in the prompt
edit-batch -i "*.jpg" -o out/ -p prompt.txt
```

**Inline aspect ratio (`ratio:<W>:<H>`):**

Prompt lines can embed an aspect ratio override using `ratio:<W>:<H>` syntax. This overrides `--ratio` from the command line for that prompt line.

```
# prompt.txt
Wide cinematic shot ratio:16:9
Square format ratio:1:1
```

**Inline steps (`steps:<int>`):**

Prompt lines can embed a step count override using `steps:<int>` syntax. This overrides `--steps` from the command line for that prompt line.

```
# prompt.txt
Quick draft steps:4
High quality render steps:20
```

Here's an example. This is 960 frames. 

Look at how frame-matched it is with the original. I even have a nice little peek-a-boo window to compare


https://github.com/user-attachments/assets/08e5e7ea-d49c-4cbd-9391-237583cf7396

A version posted on YouTube: https://youtu.be/8TdXRJQygyY?si=RCVXLUbkEInJ_Z0r

I did this for over 5,000 frames in the video, automatically with edit-batch. Here's a few up close!
<table>
  <tr>
    
<td><img width="1440" height="1072" alt="03884" src="https://github.com/user-attachments/assets/eb75541e-6e08-44e6-9d0a-ed8b52146e46" /></td>
<td><img width="1440" height="1072" alt="03534" src="https://github.com/user-attachments/assets/5f1fc3f1-e6f8-41cc-a959-4f4714ddeedc" /></td></tr><tr>
<td><img width="1440" height="1072" alt="03431" src="https://github.com/user-attachments/assets/d243e9b4-359d-4587-9b9c-6346392cb351" /></td>
<td><img width="1440" height="1072" alt="03575" src="https://github.com/user-attachments/assets/54129fcd-5101-4c45-850e-aca1aed59d14" /></td>
</tr>
</table>



### Text Encoders

By default, edit-batch uses the censored FLUX text encoder. Alternative text encoders can be enabled:

- `--exact`: Loads [dx8152/Flux2-Klein-9B-Consistency](https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency) LoRA for improved consistency
- `--nsfw`: Uses [ponpoke/flux2-klein-9b-uncensored-text-encoder](https://huggingface.co/ponpoke/flux2-klein-9b-uncensored-text-encoder) text encoder for unrestricted content

```bash
# Use exact encoder (LoRA)
edit-batch --exact -i "*.jpg" -o out/ -p prompt.txt

# Use uncensored encoder
edit-batch --nsfw -i "*.jpg" -o out/ -p prompt.txt
```

### HiDream-O1-Image Mode

Use `--model hidream` to run [HiDream-O1-Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image), a natively unified 8B image generation model. This is text-to-image only (no img2img conditioning) — input image globs provide size reference but aren't used for content.

```bash
# Basic text-to-image
edit-batch --model hidream -o out/ -p prompt.txt --width 1024 --height 1024

# Use dev model (28-step distilled variant)
edit-batch --model hidream --model-type dev -o out/ -p prompt.txt

```

You'll need the HiDream repo dependencies installed (`pip install -r /path/to/HiDream-O1-Image/requirements.txt`) and `transformers>=4.57.1`.

**HiDream-only flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `flux` | Model to use: `flux`, `hidream`, `boogu`, `qwen-image-2.1`, `flux3`, `minimax`, or `ideogram` |
| `--model-type` | `full` | `full` (25 steps, guidance 5.0) or `dev` (28 steps, guidance 0.0) |
| `--guidance-scale` | * | Guidance scale (5.0 full, 0.0 dev) |
| `--seed` | `42` | Random seed for reproducibility |

### Boogu-Image-0.1-Edit-Turbo GGUF Mode

Use `--model boogu` to run [Boogu-Image-0.1-Edit-Turbo](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit-Turbo), a 10B unified image editing model with DMD few-step inference.

When no `--boogu-path` is given, the script automatically:
1. Clones the [Boogu-Image](https://github.com/BOOGU-Project/Boogu-Image) repo on first run
2. Downloads the GGUF-quantized transformer (Q4_1, ~6.9 GiB) from HuggingFace
3. Loads the Qwen3VL MLLM in 4-bit via bitsandbytes to save VRAM

The pipeline runs in **DMD turbo mode** (4 steps, no CFG by default). When the default guidance scales (`--text-guidance-scale 5.0 --image-guidance-scale 1.0`) are unchanged, the script auto-adjusts both to 1.0 for DMD.

```bash
# Basic image editing
edit-batch --model boogu -i "*.jpg" -o out/ -p prompt.txt

# Text-to-image only (no input image)
edit-batch --model boogu -o out/ -p prompt.txt --width 1024 --height 1024
```

**Boogu flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--boogu-path` | — | Path to local full-precision Boogu-Image-0.1-Edit directory (skips GGUF auto-setup) |
| `--text-guidance-scale` | `5.0` | Text guidance scale; auto-set to 1.0 for DMD turbo if defaults unchanged |
| `--image-guidance-scale` | `1.0` | Image guidance scale |

**Requirements:** `bitsandbytes` (installed automatically) for 4-bit MLLM quantization. ~12 GiB VRAM needed for 1024² generation.

### Qwen-Image-2.1 Mode

Use `--model qwen-image-2.1` to run [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), a unified 7B text-to-image generation and image editing model with native RGBA transparency and up to 10 reference images for multi-subject composition.

Requires a diffusers release with `QwenImage21Pipeline` (upstream PR [#14804](https://github.com/huggingface/diffusers/pull/14804), not yet in pip releases) and `transformers>=5.17`:

```bash
pip install -U "git+https://github.com/huggingface/diffusers" "transformers>=5.17" accelerate
```

For the **uncensored Q4 path** (`-nsfw`) the script instead shells out to [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (`sd-cli`), the engine the Qwen-Image-2.1 GGUF ecosystem uses — no diffusers load required. See "Uncensored Q4 / sd.cpp backend" below.

```bash
# Image editing (input image is the edit target)
edit-batch --model qwen-image-2.1 -i "*.jpg" -o out/ -p prompt.txt

# Text-to-image
edit-batch --model qwen-image-2.1 -o out/ -p prompt.txt --width 1024 --height 1024

# Multi-reference composition: input + -r/-rf refs + inline ref: all become condition images
edit-batch --model qwen-image-2.1 -i "photo.jpg" -r "refs/*.jpg" -o out/ -p prompt.txt
```

**Qwen notes:**
- Defaults to **20 inference steps** (`-s` overrides); flow-matching, so quality barely improves past 20. The model is meant to be sampled without CFG guidance (`true_cfg_scale=1.0`).
- The input image and every reference (from `-r`/`-rf`, inline `ref:`, or `--cumulative` outputs) are passed together as condition images to the pipeline's `image` argument (capped at 10).
- Use the transparency prompt format for RGBA output: `This is an RGBA image with transparency. <desc>. The image has alpha channel and the background is transparent.`
- **Memory:** the model is ~16B params total (7.1B DiT + 8.8B Qwen3-VL text encoder + 0.34B fp32 VAE ≈ 33 GB in bf16/fp32), so it only fits a 24 GB card because edit-batch uses `enable_model_cpu_offload()` — one component resident at a time. **Do not** switch to `.to("cuda")`; the Quick Start snippet on the model page does that and OOMs instantly at any resolution (measured). With offload on a 24 GB 4090: 1024² t2i peaks ~16.4 GiB, a 128 px edit of a 3024×4032 photo ~19.1 GiB. **Reference image size is irrelevant**: the pipeline inflates every condition image to ~`output_resolution`² (1024² default) before encoding, so a 180×180 thumbnail costs the same VRAM as a full-size photo — the memory scales with ref *count*, not ref size. Measured limit at the default: 2 refs fine (~19.1 GiB), 4+ refs OOM. Lower `--output-resolution` (e.g. `--output-resolution 512`) to shrink ref encoding cost without changing your requested output size: 8 refs at 512 fit in ~19.1 GiB and all 10 in ~20.4 GiB. The script clamps qwen output to a max side of 1024 by default — native 2K (2048², ~16k latent tokens) is the true 24 GB breaker; raise the cap with `-w`/`-h` or `--max-width`/`--max-height`.

#### Uncensored Q4 / sd.cpp backend (`-nsfw`)

`-m qwen-image-2.1 -nsfw` runs the **uncensored** [Qwen-Image-2.1 GGUF](https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-GGUF) through `sd-cli` (Vulkan backend) instead of the diffusers pipeline, matching how the 400k+ GGUF downloads are actually run on consumer cards. Everything runs on the GPU: quantized DiT (Q4 ~4.6 GB), the Qwen3-VL encoder (~4.3 GB) and the VAE all fit in ~24 GB VRAM. Do **not** pass `--offload-to-cpu` here — it forces weights to RAM and at 1024² + refs the model manager CPU-falls back (prefix caching disabled, encoder recomputed every step, ~30 min/image); sd.cpp streams weights automatically when VRAM runs out.

Setup (one-time): install the `stable-diffusion.cpp` **Vulkan** Linux build (sd.cpp ships no Linux CUDA prebuilt — Linux releases are CPU / Vulkan / ROCm only; CUDA requires a source build with `-DSD_CUDA=ON`) and the companion files next to the model:

```bash
# 1. sd-cli binary -> ~/.cache/flux-batch/sd-cpp/
#    (sd-master-...-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip from
#     https://github.com/leejet/stable-diffusion.cpp/releases;
#     the plain ...-x86_64.zip is the CPU-only build)
#    Needs a Vulkan-capable driver (nvidia_icd.json + libvulkan.so.1); the
#    4090 then shows up as "Vulkan0" and all compute runs on the GPU.

# 2. companions -> ~/.cache/flux-batch/qwen-2.1-sd/
#    Qwen3VL-8B-Instruct-Q4_K_M.gguf            (text encoder, Q4_K_M)
#    mmproj-Qwen3VL-8B-Instruct-F16.gguf        (vision encoder, required for refs/editing)
#    qwen_image_2.1_vae_bf16.safetensors        (VAE)

# 3. the uncensored DiT -> repo root (or point --qwen-gguf at it)
#    qwen-image-2.1-UC-Q4_0.gguf                (Q4_0; Q4_K_M recommended)
```

Then:

```bash
edit-batch -m qwen-image-2.1 -nsfw -p "prompt.txt" -o out/ --width 1024 --height 1024  # t2i
edit-batch -m qwen-image-2.1 -nsfw -i "photo.jpg" -r "refs/*.jpg" -o out/ -p prompt.txt  # edit + refs
```

`--qwen-backend` forces the engine: `auto` (default; sd when `-nsfw` and `--qwen-gguf` exists, else diffusers), `sd`, or `diffusers`. `--qwen-gguf` points at the DiT GGUF; `--qwen-sd-dir` overrides the companion directory; `--qwen-sd-cfg` and `--guidance-scale` set CFG (default 6.0). `--output-resolution` maps to sd-cli's `vae_input_max_pixels` (i.e. `resolution²`) to control ref encode cost.

#### NSFW Qwen-Image-2.1 LoRA

`-nsfw` auto-applies [Wickedlizerd/NSFW-Qwen-Image-2.1-LoRA](https://huggingface.co/Wickedlizerd/NSFW-Qwen-Image-2.1-LoRA) on top of the uncensored GGUF. It is downloaded once to `~/.cache/flux-batch/loras/nsfw_qwen_21.safetensors` and verified against its published SHA-256 on every use.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--qwen-lora` | cached NSFW LoRA | LoRA path or URL; empty means "no LoRA" |
| `--qwen-lora-strength` | `1.0` | `--lora-strength` multiplier passed to sd-cli |
| `--no-qwen-lora` | off | With `-nsfw`, use the uncensored GGUF alone |
| `--qwen-sampler` | `euler` | sd-cli `--sampling-method` |
| `--qwen-scheduler` | model default | sd-cli `--scheduler` |

The LoRA is documented against **`er_sde` + `beta` scheduler + ≥25 steps**, so pass those for best results:

```bash
edit-batch -m qwen-image-2.1 -nsfw -p prompt.txt -o out/ -i "in/*.jpg" \
  -s 25 --qwen-sampler er_sde --qwen-scheduler beta
```

Two caveats:

- **This needs a patched `sd-cli`.** Upstream has no CLI flag to load a LoRA file (only `--lora-model-dir` / `--lora-apply-mode`), even though the C API supports `sd_lora_t`. `edit-batch` therefore uses a second binary at `~/.cache/flux-batch/sd-cpp-lora/sd-cli` and only when a LoRA is requested; plain `-nsfw` runs keep using `~/.cache/flux-batch/sd-cpp/sd-cli`. Apply [`sd-cpp-lora.patch`](sd-cpp-lora.patch) to a checkout of stable-diffusion.cpp at `88411ef` and build it:

  ```bash
  git clone https://github.com/leejet/stable-diffusion.cpp && cd stable-diffusion.cpp
  git checkout 88411ef && git apply /path/to/sd-cpp-lora.patch
  apt-get install -y glslc spirv-headers
  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_VULKAN=ON -DGGML_VULKAN=ON
  cmake --build build -j"$(nproc)"
  mkdir -p ~/.cache/flux-batch/sd-cpp-lora
  install -m755 build/bin/sd-cli ~/.cache/flux-batch/sd-cpp-lora/sd-cli
  ```

- **160 of 192 target modules apply.** sd.cpp logs the 32 unused `img_mlp.gate_up` A/B tensors as `attn_norm`-style mismatches: the LoRA targets a fused `img_mlp.gate_up`, while sd.cpp names those weights `img_mlp.gate_layer` and `img_mlp.proj`. A plain alias is not enough — the fused tensor has to be split before mapping. The remaining 320/384 tensors do apply, and the rest of the LoRA (attention `to_q`/`to_k`/`to_v`/`to_out.0` and `img_mlp.out`) is correct.

**Ref distribution (Qwen montage avoidance):** Qwen-Image-2.1 treats **≥2 reference images as "multi-subject composition"** (it reproduces them side-by-side — e.g. "person on the left, coat on the right") instead of actually editing. To keep big batches unattended, refs from `-r`, `-rf`, and inline `ref:` are pooled and **round-robin delivered by image index**: each output gets at most `--qwen-refs-per-image` refs (default **1**), i.e. the `-i` input (edit target) plus the next rotating ref — `-r "coats/*.jpg"` on a 100k input batch cycles the coat pool across all outputs with no montage. Set `--qwen-refs-per-image 0` for pure single-image edit mode (input only, identity-preserving). Raised values (2+) explicitly opt back into composition mode. Each iteration prints `qwen refs[N]: <input> + inline:...` so you can see exactly which refs (including inline `ref:` tokens) reached the model; sd.cpp's tensor-load log spam is filtered to WARN/ERROR only.

**Measured performance (24 GB 4090, Vulkan, Q4 UC DiT):** t2i at 1024² = ~2.7 s/it (55 s/20 steps), refs (image editing) up to 768² max side = ~2 s/it — both no retry. At **1024² + refs** sd-cli's FP32 ref-prefix cache (~4 GiB per 4096 tokens) misses by ~60 MB, so it drops the cache and recomputes the full sequence every step: **~30 min/image** — the script warns when it sees refs above 768. Keep ref/editing jobs ≤ 768² (edit-batch warns if you exceed it); 1024² is for t2i.

### FLUX.3 Image Klein Mode

Use `--model flux3` to run [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein), BFL's 5.6B open-weights model that unifies text-to-image, single-reference editing, and multi-reference composition (up to 10 reference images) in one flow-mapping model.

The checkpoint is **gated**: accept the FLUX Kommunity License on the model page, then `huggingface-cli login` (or `export HF_TOKEN=...`).

```bash
# Image editing (input image is the edit target)
edit-batch --model flux3 -i "*.jpg" -o out/ -p prompt.txt

# Text-to-image
edit-batch --model flux3 -o out/ -p prompt.txt --width 1024 --height 1024

# Quantized transformer (recommended on a 24 GB card: ~5.6 GB vs 11.2 GB bf16, and Ada
# e.g. the RTX 4090 runs the fast fp8 kernels natively)
edit-batch --model flux3 --flux3-quant fp8r -i "*.jpg" -o out/ -p prompt.txt
```

**Prompting:** the model takes **full scene captions**, not short prompts — a bare request sent as-is produces mediocre output. Two options:
- Write full scene captions in the prompt file (framing, subject, background, lighting, style).
- `--flux3-pup` runs BFL's 9B [prompt upsampler](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup) (~18.8 GB, downloaded on first use) once per image before the text encoder, expanding your request (and reference images) into a caption. On a 24 GB card pair this with `--flux3-quant fp8r` — the upsampler pass nearly fills the card. By default the upsampler is off and prompts are encoded as written.

**NSFW / sd.cpp backend (`-nsfw`):** `-m flux3 --nsfw` runs the whole pipeline through `sd-cli` (Vulkan) on the uncensored AtomicChat releases instead of the gated BFL repo: [FLUX-3-Image-Klein-TE-Uncensored-GGUF](https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF) (the Qwen3-VL-4B text encoder with its refusal direction projected out, as a drop-in `--llm`) and [FLUX-3-Image-Klein-pup-Uncensored-GGUF](https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF) (the refusal-free 9B prompt upsampler, run through llama.cpp when `--flux3-pup` is on). The uncensored encoder only runs in stable-diffusion.cpp — that's why this route is sd.cpp — and the open Klein pipeline has no image-side filter to remove, so this changes the encoder/upsampler, not a content gate. The DiT, VAE and the encoder's vision projector come from [AtomicChat/FLUX-3-Image-Klein-GGUF](https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-GGUF) (default DiT: AD-Q5_K, ~4.4 GB); everything auto-downloads to `~/.cache/flux-batch/flux3-sd/` on first use. Runs the distilled schedule: 16 steps at CFG 1, euler, BFL's default time shift.

```bash
edit-batch -m flux3 --nsfw -o out/ -p prompt.txt --width 1024 --height 1024      # t2i
edit-batch -m flux3 --nsfw --flux3-pup -i "*.jpg" -o out/ -p prompt.txt          # edits, captioned per image
```

Requires `sd-cli` built from stable-diffusion.cpp `master` with FLUX.3 support (leejet/stable-diffusion.cpp#2143) at `~/.cache/flux-batch/sd-cpp/sd-cli` (the same binary as the Qwen sd path) and llama.cpp's `llama-cli` on `PATH` or at `~/.cache/flux-batch/llama.cpp/llama-cli` for the upsampler.

**Multi-reference:** pass references with `-r`/`-rf`/inline `ref:` exactly like the Qwen mode (the `-i` input image is the first reference); address them in the prompt as `<ref_image_0>`, `<ref_image_1>`, ... in list order, e.g. "the hat <ref_image_1> on the person <ref_image_0>". Layout editing works too: append the JSON bounding-box list to the caption as documented in the [BFL docs](https://docs.bfl.ai/flux_3/flux3_image_bounding_boxes). Each reference adds ~4k tokens to every denoise step, so keep the pool small — `--flux3-refs-per-image` round-robin cycles the pool like `--qwen-refs-per-image`.

**Memory:** always runs with automatic CPU offload (one component on the GPU at a time), same as the other backends. bf16 is an 11.2 GB transformer + ~8 GB Qwen3-VL-4B text encoder; `--flux3-quant fp8r` halves the transformer (fast kernels on Ada/Hopper, `nvfp4` is Blackwell-only and needs flashinfer). H100 reference (bf16, no offload): 1024² t2i 16 steps ≈ 1.9 s, one 1024² reference ≈ 3.9 s, peak 23.8 GiB. The script clamps output to a max side of 1024 by default; raise it with `-w`/`-h` or `--max-width`/`--max-height`.

**Distilled vs base:** the default `--flux3-model` is the **distilled** checkpoint (16 steps, no CFG — `-s 16` is the default, `-s` overrides). The undistilled [black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) runs 50 steps with CFG (default `--guidance-scale 3.5`) and is what you fine-tune (LoRA support is included in the pipeline):

```bash
edit-batch --model flux3 --flux3-model black-forest-labs/flux-3-image-klein-base -s 50 --guidance-scale 3.5 -o out/ -p prompt.txt
```

### MiniMax-H3-Image Mode

MiniMax's 16-megapixel generation + editing model (33B H3 transformer without the audio layers), distilled to **exactly 6 steps at CFG 1** with one output head per step, and no negative prompt. It runs the same way as the FLUX.3 sd path: the GGUF DiT + text encoder + VAE go through `sd-cli` (Vulkan), all auto-downloaded to `~/.cache/flux-batch/minimax-h3-sd/` on first use.

```bash
# Image editing (input image is the edit target; references are <Picture 1>, <Picture 2>, ...)
edit-batch -m minimax -i "in/*.jpg" -o out/ -p prompt.txt

# Text-to-image
edit-batch -m minimax -o out/ -p prompt.txt --width 2048 --height 2048
```

**Weights (all auto-downloaded):** DiT [AtomicChat/MiniMax-H3-Image-GGUF](https://huggingface.co/AtomicChat/MiniMax-H3-Image-GGUF) `MiniMax-H3-Image-AD-Q4_K.gguf` (11.6 GB, importance-matrix quantization — `AD-Q5_K`/`AD-Q6_K`/`Q8_0` are higher quality if you have the VRAM) · text encoder [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF) `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` (18.2 GB Qwen3-VL-32B; the vision tower is included, so `-i`/`-r` reference edits need no extra mmproj) · VAE [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) `vae/minimax_h3_image_vae_fp16.safetensors` (1.2 GB).

**Sizing:** the model's working range is ~4–20 MP (it is best around 16 MP: 4096×4096, 4736×3552, 5024×3360, 5472×3072, 6272×2688 and portrait swaps). The default max side is 2048; raise it with `-w`/`-h` (both sides are rounded to multiples of 32). On a 24 GB card, 2048² takes ~20–40 s per image and 4096² several minutes — the DiT and the 18 GB encoder stream through VRAM.

**Prompts:** the model expects a long, complete English description of the whole image (MiniMax's API expands short prompts with H3-Image-Context-IR; there is no local upsampler wired in yet). For edits, name what to preserve, then what to change, then describe the target image in full. Up to 16 reference images are supported — `--mm3-refs-per-image` round-robins the pool like the other backends.

**Steps are fixed at 6** (the per-step output heads are distilled for exactly 6 NFEs on the checkpoint's own sigma schedule), so `-s` is ignored and there is no guidance scale or negative prompt.

Requires `sd-cli` built from stable-diffusion.cpp `master-1088` or newer (MiniMax-H3-Image support, leejet/stable-diffusion.cpp#2324) at `~/.cache/flux-batch/sd-cpp/sd-cli` — the same binary as the FLUX.3/Qwen sd paths.

**License:** the [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) is territorial (per the community quantizers' read of it, it excludes the US/EU/UK/KR) and forbids circumventing its safety guardrails — check it before use.

### Ideogram 4.6 dev Mode

Use `--model ideogram` to run [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), Ideogram's open-weight 9.3B editing/generation model built for precise edits: it changes what the prompt asks for and keeps the rest of the image. A fully single-stream DiT whose text encoder is Qwen3-VL-8B-Instruct, sampled **without classifier-free guidance in 12 steps** (one transformer pass per step).

The weights are **gated**: accept the [Ideogram 4.6 Non-Commercial license](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) on the model page, then `huggingface-cli login` (or `export HF_TOKEN=...`).

```bash
# Image editing (input image is the edit target; output comes back at its size)
edit-batch --model ideogram -i "*.jpg" -o out/ -p prompt.txt

# Text-to-image (no input: -w/-h required, else 1024x1024)
edit-batch --model ideogram -o out/ -p prompt.txt --width 1024 --height 1024

# Quantized weights on a 24 GB card (fp8 ~21 GB / nf4 ~14 GB downloads incl. encoder+VAE)
edit-batch --model ideogram --ideogram-model ideogram-ai/Ideogram-4.6-dev-nf4 -i "*.jpg" -o out/ -p prompt.txt
```

**Prompting:** describe **one change at a time** and say what to keep ("change the coat to deep green, keep everything else the same") — chain results back in as inputs for multi-turn edits. Plain natural language works; Ideogram's structured JSON captions give more control (color palettes, bounding boxes) but there is no magic-prompt upsampler wired in here yet.

**Multi-reference:** pass references with `-r`/`-rf`/inline `ref:` like the other edit backends (the `-i` input image is the first reference); refer to them by position in the prompt ("put the jacket from image 2 on the person in image 1"). The pipeline's limit is a token budget (~20480 ref tokens; ~16 full-size refs), and oversized references are auto-resized. `--ideogram-refs-per-image` round-robins the pool like the other backends.

**Sizing:** with an input image, omit `-w`/`-h` — the edit comes back at the reference's size (snapped to a 32px grid), which is what precise editing wants. Text-to-image needs explicit dimensions; sides must be multiples of 16, ≥256, aspect ratio ≤6:1, and total pixels ≤4096×4096.

**Steps:** the recommended preset is 12 steps at guidance 1.0 (no CFG); `-s` overrides the step count. `--guidance-scale > 1` adds a negative-prompt pass per step — only useful for LoRAs trained with caption dropout (`--ideogram-negative-prompt`).

**Snapback:** on by default, the pipeline re-blends the reference image's colors/details back onto the edit (needs opencv-python, already in requirements); disable with `--ideogram-no-snapback`.

**Memory:** always runs with CPU offload. The bf16 repo is a 38 GB download; on a 24 GB card use the [fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) or [nf4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) weights via `--ideogram-model` (the loader detects the quantization from the checkpoint).

**License:** code is Apache-2.0; the weights are non-commercial (commercial use allowed under US$1M annual revenue). Check it before building on outputs.

### BRIA Fibo 2.0 Mode (`flux-batch`)

A separate, lighter entrypoint (`flux-batch`, not `edit-batch`) for FLUX.2 [klein] and BRIA Fibo 2.0 community GGUFs. It takes one prompt file and applies it across an input glob (or does text-to-image with no `-in`). Fibo 2.0 needs `diffusers>=0.42` (first release with `BriaFibo2Pipeline`) and accepted [BRIA Fibo 2.0](https://huggingface.co/briaai/Fibo-2.0-dev) (CC BY-NC 4.0) / [Edit Turbo](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) licenses; the text encoder (Qwen3-VL 4B) and VAE load from those gated repos.

| `--model` | Base | GGUF (default Q4_0) | Defaults |
|-----------|------|---------------------|----------|
| `klein` (default) | FLUX.2 klein 9B — t2i + editing | [unsloth/FLUX.2-klein-9B-GGUF](https://huggingface.co/unsloth/FLUX.2-klein-9B-GGUF) | 4 steps, guidance 4.0 |
| `fibo2` | BRIA Fibo 2.0 Dev — t2i + editing | [realrebelai/Fibo-2.0_GGUFs](https://huggingface.co/realrebelai/Fibo-2.0_GGUFs) | 30 steps, guidance 5.0 |
| `fibo2-turbo` | BRIA Fibo 2.0 Edit Turbo — **editing only** | [realrebelai/Fibo-2.0_GGUFs](https://huggingface.co/realrebelai/Fibo-2.0_GGUFs) | 4 steps, guidance 1.0 |

Per-model defaults apply unless overridden with `--gguf`, `--steps`, or `--guidance`. The rebel GGUF repo also has Q5_0/Q8_0 variants (higher quality, more VRAM); the `*_w4a8_convrot.safetensors` / ComfyUI int8-convrot files use rotated weights and are **not** supported.

```bash
# klein: batch edit
flux-batch -in "*.jpg" -out new/ 'repaint this as a disney cartoon'

# fibo2: text-to-image
flux-batch --model fibo2 -out new/ 'a red vintage bicycle on a narrow mediterranean street'

# fibo2-turbo: fast batch edit
flux-batch --model fibo2-turbo -in "*.jpg" -out new/ 'make the background a snowy forest'

# fibo2: edit one image plus a reference (addressed as <image_2>)
flux-batch --model fibo2 -p p.txt -in "photo.jpg" --ref "palette.png" -out new/ 'repaint <image_1> using the colors of <image_2>'
```

Text-to-image mode (no `-in`) writes `img-<n>.png`. The prompt file is reread before each image (only the first line), so you can edit it mid-batch; edit outputs match the input aspect ratio (rounded down to a multiple of 16).

**Fibo 2.0 prompts (structured captions):** Fibo accepts freeform text but was trained on structured JSON captions. If the prompt line starts with `{` it is passed through as-is, e.g. `{"short_description": "...", "objects": [...], "background_setting": "...", "lighting": {...}, "style_medium": "photograph"}`. For edits, combine an instruction with a caption of the result: `{"edit_instruction": "make it winter", "short_description": "the same bicycle on a snowy street"}`.

**How the Fibo 2.0 GGUF loading works:** diffusers has no single-file path for `BriaFibo2Transformer2DModel`, so `fibo2_loader.py` maps the community GGUF tensors (native ComfyUI names) onto the diffusers layout — verified bit-exact against the bf16 weights in [briaai/Fibo-2.0-dev](https://huggingface.co/briaai/Fibo-2.0-dev): fused `attention.qkv` → `to_q`/`to_k`/`to_v` (3-way row split), `to_kv` → `to_k`/`to_v` (2-way split), `feed_forward.w13` → `w1`/`w3` (dropping the 9728→9536 zero padding), `feed_forward.w2` trimmed to 9536 in-features, and everything else (norms, biases, adaLN, gates, embedders, `latent_queries`) direct. Q4_0/Q5_0/Q8_0 tensors stay quantized inside `GGUFLinear` layers; BF16/F32 tensors are dequantized once at load.

### Skeleton ControlNet Mode

Use `--skeleton` to guide generation with detected human poses or custom skeleton images:

```bash
# Auto-detect pose from input images and apply skeleton control
edit-batch --skeleton -in "*.jpg" -out pose_out/ -p prompt.txt

# Pure skeleton lines (no Canny edges)
edit-batch --skeleton --skeleton-mode skeleton -in "*.jpg" -out pose_out/ -p prompt.txt

# Use pre-generated skeleton image (reused for all inputs)
edit-batch --skeleton --skeleton-image pose.png -in "*.jpg" -out out/ -p prompt.txt

# Use globbed skeleton images paired with input images
edit-batch --skeleton --skeleton-image "poses/*.png" -in "*.jpg" -out out/ -p prompt.txt

# Adjust control strength (0.0-1.0)
edit-batch --skeleton --skeleton-strength 0.8 -in "*.jpg" -out out/ -p prompt.txt
```

**Skeleton modes:**
- `auto` (default): Renders skeleton lines, then applies Canny edge detection
- `skeleton`: Pose skeleton lines only
- `edges`: Skeleton lines + Canny edges on skeleton
- `canny`: Canny edge detection on original input image

### Required Flags

| Flag | Description |
|------|-------------|
| `-p` / `--prompt` | Prompt file |
| `-o` / `--out` | Output directory |

### Optional Flags

| Flag | Default | Description |
|------|---------|-------------|
| `-i` / `--in` | — | Glob pattern for input images (e.g. `"*.jpg"`) |
| `-c` / `--count` | `1` | Number of images to make |
| `--cumulative` | false | Chain generations: each output becomes a reference for the next (boogu: added as `input_images`; other models: tracked in memory) |
| `-d` / `--device` | `cuda` | Torch device |
| `-s` / `--steps` | `4` | Inference steps |
| `-r` / `--ref` | — | Reference image(s) for style/content. Supports glob patterns; matched files cycle in cadence with input images |
| `--skeleton` | — | Enable skeleton ControlNet mode for pose-guided generation |
| `--skeleton-mode` | `auto` | Skeleton extraction mode: `auto`, `skeleton`, `edges`, `canny` |
| `--skeleton-strength` | `0.6` | ControlNet conditioning scale (0.0-1.0) |
| `--skeleton-image` | — | Pre-generated skeleton/control image (supports glob patterns) |
| `--controlnet` | `InstantX/FLUX.1-dev-Controlnet-Canny` | ControlNet model |
| `--exact` | false | Use [exact](https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency) text encoder (LoRA) |
| `--nsfw` | false | FLUX.2: [uncensored](https://huggingface.co/ponpoke/flux2-klein-9b-uncensored-text-encoder) text encoder + anatomy fixer LoRA. FLUX.3: sd.cpp backend with the [uncensored](https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF) text encoder (+ uncensored prompt upsampler with `--flux3-pup`) — see the FLUX.3 section |
| `--nsfw-lora` | — | Custom LoRA URL/path for --nsfw (default: Klein anatomy fixer from CivitAI) |
| `--lora-strength` | `2.5` | LoRA strength (recommended range: 1.0-3.0) |
| `--scale` | `1.0` | Output size multiplier relative to input (e.g. 0.5 for half, 2.0 for double) |
| `--max-width` | — | Maximum width constraint; overrides `--scale`, maintains aspect ratio |
| `--max-height` | — | Maximum height constraint; overrides `--scale`, maintains aspect ratio |
| `--ratio` | — | Target aspect ratio (e.g. `16:9`, `4:3`); applied after scale/max constraints, then reclamped to max bounds |
| `--output-resolution` | `1024` | Qwen-Image-2.1 only: target side length every condition/reference image is resized to before encoding; lower it (e.g. 512) to fit many refs in 24 GB VRAM |
| `--qwen-backend` | `auto` | Qwen-Image-2.1 engine: `auto` (sd when `-nsfw` and the Q4 GGUF exists, else diffusers), `sd`, or `diffusers` |
| `--qwen-gguf` | `./qwen-image-2.1-UC-Q4_0.gguf` | Uncensored Qwen-Image-2.1 diffusion GGUF for the sd backend |
| `--qwen-sd-dir` | `~/.cache/flux-batch/qwen-2.1-sd` | Directory with Qwen3VL text encoder, mmproj, and VAE for the sd backend |
| `--qwen-sd-cfg` | `6.0` | CFG scale for the sd backend (overridden by `--guidance-scale`) |
| `--qwen-lora` | cached NSFW LoRA | Qwen-Image-2.1 LoRA path or URL; auto-applied with `-nsfw` (requires the patched `sd-cli`) |
| `--qwen-lora-strength` | `1.0` | Multiplier for `--qwen-lora` |
| `--no-qwen-lora` | off | With `-nsfw`, use the uncensored GGUF without the LoRA |
| `--qwen-sampler` | `euler` | sd-cli `--sampling-method`; the NSFW LoRA is documented against `er_sde` |
| `--qwen-scheduler` | model default | sd-cli `--scheduler`; the NSFW LoRA is documented against `beta` |
| `--qwen-refs-per-image` | `1` | Qwen round-robin refs per output (from `-r`/`-rf`/inline, cycled by image index); avoid montage. `0` = input-only edit mode |
| `--flux3-model` | `black-forest-labs/flux-3-image-klein` | FLUX.3 Image Klein repo or local dir: distilled (16 steps, no CFG) or `black-forest-labs/flux-3-image-klein-base` (50 steps, CFG 3.5). Gated — accept the license and `huggingface-cli login` |
| `--flux3-quant` | `bf16` | FLUX.3 transformer weights: `bf16` (~11.2 GB), `fp8r` (~5.6 GB, fast kernels on Ada/Hopper e.g. RTX 4090), or `nvfp4` (Blackwell only, needs flashinfer), loaded from the repo's `variants/` |
| `--flux3-pup` | off | Run the 9B FLUX.3 prompt upsampler (~18.8 GB) on each prompt before the text encoder; the model takes full scene captions, so either write them out or pass this flag |
| `--flux3-refs-per-image` | `1` | FLUX.3 round-robin refs per output like `--qwen-refs-per-image`. `0` = input-only edit mode |
| `--flux3-backend` | `auto` | FLUX.3 engine: `sd` (stable-diffusion.cpp; uncensored AtomicChat GGUFs — the `--nsfw` route), `diffusers` (BFL's gated HF weights), `auto` (sd when `-nsfw`, else diffusers) |
| `--flux3-gguf` | `FLUX-3-Image-Klein-AD-Q5_K.gguf` | FLUX.3 DiT GGUF for the sd backend (auto-downloaded from `AtomicChat/FLUX-3-Image-Klein-GGUF`) |
| `--flux3-llm` | `Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf` | FLUX.3 text encoder GGUF for the sd backend (auto-downloaded from `AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF`) |
| `--flux3-pup-gguf` | `FLUX-3-Image-Klein-pup-Uncensored-AD-IQ4_XS.gguf` | FLUX.3 prompt upsampler GGUF for the sd backend (auto-downloaded from `AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF`) |
| `--flux3-llama-cli` | `~/.cache/flux-batch/llama.cpp/llama-cli` or `PATH` | llama.cpp binary for the sd prompt upsampler |
| `--mm3-gguf` | `MiniMax-H3-Image-AD-Q4_K.gguf` | MiniMax-H3-Image DiT GGUF for `-m minimax` (auto-downloaded from `AtomicChat/MiniMax-H3-Image-GGUF`) |
| `--mm3-llm` | `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` | MiniMax-H3-Image text encoder GGUF for `-m minimax` (auto-downloaded from `unsloth/MiniMax-H3-GGUF`) |
| `--mm3-vae` | `vae/minimax_h3_image_vae_fp16.safetensors` | MiniMax-H3-Image VAE for `-m minimax` (auto-downloaded from `Comfy-Org/MiniMax-H3-Image`) |
| `--mm3-refs-per-image` | `1` | MiniMax-H3-Image round-robin refs per output (up to 16 refs supported). `0` = input-only edit mode |
| `--ideogram-model` | `ideogram-ai/Ideogram-4.6-dev` | Ideogram 4.6 dev repo or local dir (fp8/nf4 quantized repos fit 24 GB VRAM). Gated — accept the license and `huggingface-cli login` |
| `--ideogram-refs-per-image` | `1` | Ideogram round-robin refs per output like `--qwen-refs-per-image`. `0` = input-only edit mode; without refs it's text-to-image at `-w`/`-h` |
| `--ideogram-no-snapback` | off | Disable snapback (the pipeline re-blends the reference's colors/details onto the edit; needs opencv-python) |
| `--ideogram-negative-prompt` | — | Ideogram negative prompt; only used when `--guidance-scale` > 1 (the released model was not trained for CFG) |
| `--ideogram-weights-repo` | — | Override the weights repo in `--ideogram-model` (e.g. `ideogram-ai/Ideogram-4.6-dev-fp8`) while keeping the pipeline structure |
| `--offset` | `0` | Start reading prompt file from this line (default: 0) |
| `-rf` / `--ref-file` | — | File listing reference images (one per line); re-read each iteration like `--prompt`, reloads images only on content change |
| `--shuf` | false | Shuffle input file order randomly |
| `-nc` | false | No Clobber — skip existing outputs |
| `--model` | `flux` | Model backend: `flux`, `hidream`, `boogu`, `qwen-image-2.1`, `flux3`, `minimax` (MiniMax-H3-Image), or `ideogram` (Ideogram 4.6 dev) |
| `--model-type` | `full` | HiDream variant: `full` (25 steps) or `dev` (28 steps) |
| `--guidance-scale` | * | HiDream guidance scale (5.0 full, 0.0 dev); also FLUX.3 base checkpoint CFG (default 3.5; no effect on the distilled checkpoint) |
| `--text-guidance-scale` | `5.0` | Text guidance scale for Boogu |
| `--image-guidance-scale` | `1.0` | Image guidance scale for Boogu |
| `--seed` | `42` | Random seed for generation |

