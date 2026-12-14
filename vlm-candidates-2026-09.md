# VLM candidates — Qwen-Drive-1.0-4B and Cosmos3-Edge vs the deployed Cosmos-Reason2-2B

> **Living note.** Written 2026-09-18; watch items rechecked **2026-12-12**
> (Addendum 4 — official Edge-FP8 shipped, Jetson container wall unchanged,
> verdicts unchanged); Alpamayo 2 Edge for robotics noted **2026-12-14**
> (Addendum 5 — the small release exists, not runnable here). Read the addenda bottom-up for the current state; the
> body and the "today" references in it are September's.

Research note, 2026-09-18. Question: are the two new VLMs **better** than the
plan's Cosmos-Reason2-2B, and **can they be implemented** on this box
(Orin Nano 8GB, JetPack 6.2.2, pinned vLLM `0.14.0-r36.4-tegra…`)?

**Verdict up front:**

| | Better? | Implementable here today? |
|---|---|---|
| **Qwen/Qwen-Drive-1.0-4B** | **Yes — decisively** (beats even Cosmos-Reason2-**8B** on every driving-VQA metric in its card) | **No** — no vLLM support for its wrapper, no quantized checkpoint that fits 8 GB, ~5× image-token cost |
| **nvidia/Cosmos3-Edge** | Moderately (Driving avg 61.8 vs 55.7; one safety-relevant regression) | Via vLLM: **no** (needs ≥0.26, tegra stops at 0.19.0). **Revived by a third path** — see Addendum 3 |
| Cosmos-Reason2-2B FP8 (current) | baseline | serves today at 5.9–6.0 GiB |

**Recommendation: keep Cosmos-Reason2-2B for umwelt.** Neither model changes
Part 6/7. Both become interesting again on Orin NX 16GB or if official
sub-4-bit checkpoints appear (watch items at the end).

Everything below distinguishes **measured on this box** (today, 2026-09-18),
**primary-sourced** (model cards, configs, vLLM tree), and **derived**
(arithmetic/estimates — marked).

---

## Baseline — measured (umwelt.md Part 0, 2026-09-10)

- vLLM `0.14.0-r36.4-tegra-aarch64-cu126-22.04`, Cosmos-Reason2-2B FP8:
  serves at **5.9–6.0 GiB**, 711 MB available idle (544 MB after a request),
  **~19 tok/s** decode, ~0.3 s prefill at 80 prompt tokens, ~50 image tokens
  after the `longest_edge: 50176` patch.
- Ceiling for any replacement, with the 209–263 MB bare-TRT perception process
  co-resident: **~6.2–6.5 GB** for the whole vLLM stack. Non-weight vLLM
  overhead observed on this box: **~3.0–3.1 GiB** (5.9–6.0 total − 2.91 weights).
- Contract: single image ≤ ~874 prompt tokens total, 150 output tokens,
  direct answers (no CoT), ~1 query / 15 s, 6–40 s latency tolerance.

## On-box verification performed today (2026-09-18)

1. **Pinned 0.14.0 registry probe** (CPU-only throwaway container, no GPU):
   architectures top out at `Qwen3VL(Moe)ForConditionalGeneration`; **no
   `Qwen3_5*`, no Cosmos architecture**. This is *why* Reason2-2B works — it
   loads as a plain Qwen3-VL-2B post-train.
2. **ghcr.io `nvidia-ai-iot/vllm` tag list** (registry API): JetPack-6/tegra
   builds = 0.11.2 / 0.14.0 / 0.16.0-g15d76f74e / **0.19.0** (dot-form tag
   `0.19.0-r36.4.tegra-aarch64-cu126-22.04`) + `latest-jetson-orin`. **Nothing
   ≥ 0.26 exists for tegra.**
3. **0.19.0 tegra container pulled and probed** (22.3 GB, now on disk alongside
   the 0.14.0 pin — kept for future Qwen3.5 experiments; `docker rmi` to
   reclaim): vLLM 0.19.0 contains **`Qwen3_5ForConditionalGeneration`** ✔,
   no `*Drive*`, no Cosmos. So a Qwen3.5-family serving vehicle exists on this
   JetPack — a Cosmos3 one does not.

---

## Qwen/Qwen-Drive-1.0-4B

### Identity (primary)

- HF `Qwen/Qwen-Drive-1.0-4B`, released 2026-08-27, **Apache-2.0**, arXiv
  2609.00111. Base: **Qwen3.5-4B** (not Qwen3-VL) — the natively-multimodal
  generation with a **hybrid 3× Gated-DeltaNet (linear attention) + 1× full
  attention** layout; 4.54B params, 32 layers, hidden 2560, vocab 248k.
- The repo is a **planner bundle**: VLM at root (9.1 GB BF16) +
  `planner-sft/`/`planner-rl/` (1.0B planning expert) + `perception/` (BEV
  head). 4B is the only size. **No official FP8/INT4/AWQ** — only 3 community
  MLX (Apple-only) quants.
- Official runtime = custom `qwen_drive` transformers package, *"a GPU with
  24 GB+ of memory is recommended"*. No vLLM recipe anywhere official.
  `config.json` → `architectures: ["QwenDriveForPlanning"]`, `model_type:
  "qwen_drive"` — **not registered in vLLM at all** (any version).

### Capability (model card table, authors' own runs)

| Benchmark | Qwen-Drive-1.0-SFT | Cosmos-Reason2-8B | Qwen3.5-4B base |
|---|---|---|---|
| LingoQA | **77.8** | 59.6 | 70.4 |
| Ego3D RMSE ↓ | **7.78** | 12.62 | 13.17 |
| VLAD | **66.5** | 56.4 | 65.4 |
| SURDS | **66.1** | 19.5 | 53.0 |
| WaymoQA all | **74.5** | 57.9 | 67.1 |
| CoC causal | **41.3** | 1.7 | 2.6 |

Reason2-**2B** is not in the table and sits below the 8B. The driving-domain
gap over the deployed model is very large. VQA mode supports
`enable_thinking=false` (hybrid template) → direct answers fit the Part 6
contract. General VQA roughly preserved vs base.

### Implementation blockers (each independently fatal today)

1. **vLLM**: `QwenDriveForPlanning` not in vLLM; the inner
   `Qwen3_5ForConditionalGeneration` needs vLLM ≥ 0.17 — the pinned 0.14.0
   can't (probed on-box), the 0.19.0 tegra container can (probed on-box), but
   only after **repackaging** the root VLM as a standalone Qwen3.5 checkpoint
   (undocumented; GPTQModel's notes confirm the root is one).
2. **Memory** — the RedHatAI `Qwen3.5-4B-quantized.w4a16` checkpoint (the one
   Jetson AI Lab ships, 2026-04-16) is **5.28 GB**, not ~2.5: its recipe
   ignores (keeps BF16) the **entire vision tower, every GDN linear-attention
   projection, and `lm_head`**. So the realistic quant floor for this family
   is ≈ 4.5–5 GB weights → +3 GiB overhead → **over the 6.2–6.5 GB ceiling
   before perception**. A self-quant that 4-bits the GDN layers is exactly the
   undocumented, quality-risky part (and SM 8.7 gives no FP8/low-precision
   throughput anyway).
3. **Image tokens**: 1 token / 32×32 px (patch 16, merge 2). The model's own
   driving default is 921,600 px = **900 tokens/frame**; a 640×384 frame is
   ~**240 tokens** vs ~50 today. Pixel-capping via processor kwargs can
   reproduce ~50 tokens (same scheme as the Reason2 patch), but at the cost of
   resolution the driving benchmarks were not run at.
4. **Latency (derived)**: JAIL's Qwen3.5-4B W4A16 chart has no Orin Nano bar;
   AGX Orin 64 shows ~28 tok/s → bandwidth-scaled (204.8→68 GB/s) ≈ **9
   tok/s**, 150 tokens ≈ 17 s. Inside the 40 s timeout, outside the ~6 s norm;
   cooldown cadence survives.

### If it is ever attempted here

0.19.0 tegra container + repackaged inner VLM + a self-built W4A16 *that
quantizes vision+GDN* (or a future official quant) + `--max-model-len ≥ 2048`
+ pixel cap. Every step is currently unpublished territory; treat as a
separate experiment, not an umwelt integration. On Orin NX 16GB the same
arithmetic fits comfortably.

---

## nvidia/Cosmos3-Edge

### Identity (primary)

- HF `nvidia/Cosmos3-Edge`, released 2026-07-20. 4B **Mixture-of-Transformers**
  world model; the part we'd serve is the **2.4B reasoner** (2B Nemotron-dense
  text tower — *not* a Qwen post-train — + SigLIP2 vision encoder, 0.98 GB).
  Diffusion/generator tower and VAE are irrelevant to serving (~9.1 GB full
  checkpoint; vLLM loads only the reasoner ≈ 4.8 GB).
- License **OpenMDW 1.1** (commercial OK; note it is *not* the NVIDIA Open
  Model License of Reason2). **BF16 only**: *"FP4, FP8, and FP16 are not
  officially supported"* — no quantized checkpoint exists anywhere official.
- Reasoning-first: `enable_thinking` defaults **True**, card recommends
  4096+ max_tokens — the opposite of the 150-token direct-answer contract
  (direct mode exists; its quality is unbenchmarked).

### Capability (model-card benchmark image — vision-transcribed, medium confidence)

| Capability avg | Cosmos3-Edge | Cosmos-Reason2-2B |
|---|---|---|
| General | 60.7 | 57.5 |
| Robotics | 48.5 | 42.5 |
| Smart Infrastructure | 50.3 | 47.7 |
| **Driving** | **61.8** | **55.7** |

Driving singles: LingoQA 61.0 vs 58.2, StopBehavior 57.1 vs 34.6 — but
**Collision 67.3 vs 74.3 (Reason2-2B wins)**, and that is the benchmark
closest to umwelt's hazard questions. Image tokens use the same
pixels/1024 formula as Reason2 → the ~50-token budget is reproducible.

### Implementation blockers

1. **vLLM ≥ 0.26.0 required** (`cosmos3_edge.py` first appears in v0.26.0,
   2026-07-27, PR #48291; probed tag-by-tag). Tegra family stops at 0.19.0
   (verified today) — **no container for this JetPack can load it, period.**
   NVIDIA's own serving image is `vllm/vllm-openai:cosmos3`, not tegra-built.
2. **Memory**: reasoner 4.8 GB BF16 + ~3 GiB overhead ≈ 7.3–7.8 GB > 6.2–6.5
   ceiling, with **no quantized escape hatch existing**.
3. **NVIDIA's own floor for it**: Jetson AI Lab serves it with vLLM on Thor
   T5000/T4000 and AGX Orin 64GB (44–45 tok/s decode there); the 8GB Orin
   Nano is only "*validated with HF Transformers (BF16)*" — no tok/s, no
   memory figures — and the family table asks for **32 GB RAM**.
4. **Latency (derived)**: AGX Orin eager = 12.3 tok/s for a 2.4B →
   bandwidth-scaled ≈ **4 tok/s** on Nano → 150 tokens ≈ 37 s. At the edge of
   the 40 s timeout, with zero headroom.

---

## What would change the verdicts (watch items)

- **Cosmos3-Edge**: an FP8/INT4 Edge checkpoint; any tegra/JetPack-6 vLLM
  container ≥ 0.26; the standalone "Cosmos3-Edge-Reasoner" HF repo the AI Lab
  page references but which doesn't exist publicly yet.
- **Qwen-Drive**: an official W4A16/GPTQ of the 4B (with vision tower
  quantized); any 2B-class Qwen3.5-Drive release (none exists — 4B is the
  only size); llama.cpp/GGUF support for the Qwen3.5 hybrid-GDN architecture
  (would also unlock the Part 7 fallback-4 path).
- **Hardware**: the Part 7 fallback ladder already ends with "Orin NX 16GB /
  two boards" — on NX 16GB, Qwen-Drive W4A16 (~5.3 GB weights) fits with
  margin and is the obvious upgrade target; Cosmos3-Edge BF16 remains
  marginal even there.
- Meanwhile the 0.19.0 tegra container now on disk also unlocks **base
  Qwen3.5-4B W4A16** experiments — but note that checkpoint does not fit
  this box either (5.28 GB weights, see above); it is an AGX-Orin-64-class
  artifact despite the "Jetson Orin checkpoint" label.

## Sources

Primary: HF model cards + APIs + raw configs
(`Qwen/Qwen-Drive-1.0-4B`, `Qwen/Qwen3.5-4B`, `RedHatAI/Qwen3.5-4B-quantized.w4a16`,
`nvidia/Cosmos3-Edge`, `nvidia/Cosmos3-Edge-Policy-DROID`); github.com/QwenLM/Qwen-Drive-1.0
(docs/model.md, cookbook); github.com/nvidia/cosmos; vLLM tree (PR #48291,
tag-by-tag `cosmos3_edge.py` probes, docs.vllm.ai qwen3_5 page);
jetson-ai-lab.com/models/{cosmos3-edge, cosmos-reason2-2b, qwen3-5-4b};
developer.nvidia.com Cosmos3-Edge policy blog; ghcr.io registry API (tag
list, 2026-09-18); on-box probes listed above.

Secondary (marked where used): Unsloth/Spheron vLLM-version notes for
Qwen3.5; yuan.com.tw Edge-NVFP4 note. Benchmark digits for Cosmos3-Edge are
an AI transcription of the card's PNG tables — directions consistent,
individual digits unverified; the technical-report PDF was not parsed.

## Addendum — quantization landscape on the web (swept 2026-09-18)

**No usable quantized Qwen-Drive-1.0-4B exists.** HF full-text sweep: only
MLX conversions (`drivetechodyssey/Qwen-Drive-1.0-4B-VLM-mlx-{4bit,8bit,bf16}`,
`True2456/…-MLX` — Apple-only) and two byte-mirrors
(`TechnoBaptist/…`, `Yuro1991/…` — full BF16 re-uploads with `.DS_Store`
litter). No GPTQ / AWQ / GGUF / compressed-tensors anywhere. The search also
surfaces hobby DriveLM SFTs on Qwen2/3-VL bases (VishwanathAS, mradermacher
GGUFs) — old-arch community fine-tunes, not competitive with Reason2-2B's
post-training; ignore.

**But the base Qwen3.5-4B GGUF ecosystem is mature, and it changes the plan:**

- Mainline llama.cpp carries `src/models/qwen35.cpp` + `qwen35moe.cpp`
  (GitHub API, verified). **PR #19468 "support qwen3.5 series" merged
  2026-02-10** — author: *"verified with preview checkpoints from the Qwen
  Team in both vision and pure text modes (with or without mmproj file)"*;
  qwen3.5 reuses the Qwen3-VL ViT. Early "loads but garbage" reports
  (quant.cpp #94, 2026-04-13 — a *different* project's port) are not
  llama.cpp's record; llama.cpp's own arch bug history is #19683
  ("/"-token degenerate output, **CUDA + MoE only**), closed.
- The HF→GGUF converter registers `Qwen3_5ForConditionalGeneration` on both
  sides (master, fact-checked 2026-09-18): text at `conversion/qwen.py:637`,
  vision/mmproj at `conversion/qwen3vl.py:16` (`Qwen3VLVisionModel`).
  `convert_hf_to_gguf.py` is now a thin wrapper over the `conversion/`
  package.
- `unsloth/Qwen3.5-4B-GGUF`: **Q4_K_M 2.74 GB** (+ Q5_K_M 3.14, Q6_K 3.53) and
  — decisive — **`mmproj` files (0.67 GB F16)**: the 306M vision tower
  (parameter count cross-checked via `timm/qwen3_vit_306m.qwen_drive_1_0_4b`)
  is packaged for llama.cpp multimodal. Full multimodal base model at Q4:
  **~3.4 GB**. Unsloth's own docs give first-class `--mmproj` serving recipes
  (and note Ollama does *not* work with these split vision files — llama.cpp
  backends only).

**Consequence for the Qwen-Drive path:** the W4A16/llm-compressor/vLLM plan
shrinks to a conversion step. Repack the Qwen-Drive root VLM (same blocker-1
repack; the MLX conversions prove the VLM root converts cleanly) →
`convert_hf_to_gguf.py` (qwen35 arch, both text and mmproj outputs) →
Q4_K_M ≈ 2.7 GB + Drive mmproj ≈ 0.67 GB → `llama-server` (jetson-containers
has the JetPack-6 build). Budget, refined against unsloth's hardware table
(4-bit 4B = **5.5 GB total memory** guidance): expect **~4.5–5.5 GB all-in**
on the Jetson — under the 6.2–6.5 GB ceiling with perception co-resident, but
margin is **~1–1.7 GB**, not the ~2 GB estimated before the fact check. Open
risks, unchanged in kind: Q4-on-GDN quality (ablate Q4_K_M vs Q5_K_M/Q6_K;
unsloth publishes KL-divergence GGUF benchmarks for this family), qwen35
vision quality in llama.cpp vs the transformers reference, and Part 7
fallback-4's rule — llama.cpp is a separately validated backend, one GPU
server at a time. Two practical cautions from the fact check: **generate the
mmproj from the Qwen-Drive checkpoint itself** (projector output dims differ
across Qwen3.5 variants — do not reuse the base-4B mmproj), and keep the
output-sanity gate given #19683's CUDA history; unsloth documents
`--cache-type-k bf16 --cache-type-v bf16` as the gibberish mitigation.
Latency on Orin unmeasured; Reason2-2B llama.cpp precedent is ~38 tok/s
(Part 7 fallback-4), so 4B Q4 plausibly lands ~15–25 tok/s.

## Addendum 2 — other HF candidates vs Cosmos-Reason2-2B (swept 2026-09-18)

Second sweep, prompted by "any other model that could work?". The pinned
0.14.0 container's registry was re-probed on-box for non-Qwen families:
**Gemma3ForConditionalGeneration, Qwen2_5_VLForConditionalGeneration,
InternVL\*, SmolVLM, Llava\* present; no MiMo-VL vision arch** (text MiMo
only).

| Candidate | Driving evidence | Arch / loads where | 8 GB fit | Verdict |
|---|---|---|---|---|
| **XiaomiMiMo/MiMo-Embodied-7B** | LingoQA **72.0** in Qwen-Drive's card (2nd only to Qwen-Drive's 77.8; Reason2-8B is 59.6) — digit primary-verified | `Qwen2_5_VLForConditionalGeneration` → **native on the pinned 0.14.0 container**; GGUFs exist (Mungert/mradermacher) | BF16/AWQ-vLLM: no (~5.5–6 GB weights + 3 GiB overhead). llama.cpp Q4 (~4.5–5 GB + mmproj): **borderline** — at the co-residency ceiling; ~7B decode likely 8–12 tok/s | Strongest quality-per-effort alternative; memory is the whole question. Needs its own Part-0-style measurement before believing |
| **google/gemma-3-4b-it** | Driving avg 58.3 vs Reason2-2B's 55.7 (Cosmos3-Edge card, vision-transcribed) | Native on pinned 0.14.0; `gaunernst/gemma-3-4b-it-int4-awq` for vLLM; llama.cpp mmproj path standard | AWQ+vLLM ≈ at ceiling; GGUF Q4 ≈ 4.3–4.6 GB all-in — fits | The zero-new-architecture option; modest quality gain |
| **Qwen/Qwen3.5-2B** (base) | Driving 57.0 vs 55.7 (same source) | 0.19.0 container (arch verified) or GGUF | unsloth Q4_K_M **1.28 GB** + mmproj 0.67 → ~2 GB all-in | Quality ≈ parity with what's deployed; headroom toy, not a switch |
| nvidia/Alpamayo-1.5/R1 | Strong lineage (Cosmos-Reason AV distill) | — | **10B only**; the 0.5–2B DRIVE AGX students are not public | Watch for a small release |
| OpenGVLab InternVL3.5, SmolVLM2, DriveVLM repos, hobby DriveLM SFTs | InternVL3.5-8B LingoQA 46.4 (weak); rest unbenchmarked | — | — | Skip |

Reading: nothing here beats Qwen-Drive-1.0-4B on quality, and nothing beats
"already deployed" on effort. MiMo-Embodied-7B is the one genuine finding —
a driving-strong 7B on an architecture this box already serves — but it is
squeezing a 7B into the 8 GB board's worst-case slot; treat as a measured
experiment (llama.cpp Q4 + co-residency screen) and only if the Part 6.6
value test later shows Reason2-2B is the bottleneck.

Fact-check pass (2026-09-18, primary sources): Qwen-Drive card's LingoQA row
digits extracted from the raw README — 77.8 (Drive) / 59.6 (Reason2-8B) / 70.4
(base Qwen3.5-4B) / **72.0 (MiMo-Embodied-7B)** — exact match to the values
reported above. vLLM `cosmos3_edge.py` probed by tag: 404 at v0.19.0 and
v0.25.1, **200 at v0.26.0** and v0.27.0 — the Cosmos3-Edge ≥0.26 requirement
is exact.

## Addendum 3 — `ubr-physical-ai/Cosmos3-Edge-INT4-AWQ` changes the Cosmos3-Edge verdict (2026-09-18)

Found by the owner on HF; inspected same day. It is exactly the watch item
this note asked for — a quantized Edge checkpoint — plus a serving runtime
that bypasses the vLLM wall entirely.

**What it is.** INT4 AWQ (ModelOpt `W4A16_AWQ`, group 128, KV unquantized,
vision encoder FP16) of the **2.44B reasoner**, produced via NVIDIA's
**TensorRT-Edge-LLM v0.10.1** toolchain by UB Robotics for a Jetson Orin
Nano deployment (NVIDIA/OpenHackathons/Oracle Codefest 2026). Repo updated
2026-09-11; ships quantised safetensors (2.41 GB) **plus the ONNX export**
(reasoner path ≈ 2.3 GiB: `llm` 1.4 GiB INT4 + `visual` 943 MiB FP16 +
tokenizer). Licence OpenMDW 1.1 inherited.

**Their on-device Orin Nano measurements (card, 2026-09-10 update):**
decode **18.92 ms/token = 52.8 tok/s** (2.8× our Reason2-2B vLLM decode);
prefill 222 ms/512 tok; visual encoder 260 ms at 896×448; engine build
2m21s on device; peak memory **3,377 MB** (AWQ/TRT-scoped; a system-wide
~4,830 MB figure is also reported and unreconciled — quote the scope).
Either figure leaves real room next to the 209–263 MB perception process.

**Why this bypasses both old blockers.** Not vLLM at all: TensorRT-Edge-LLM
is NVIDIA's C++ LLM/VLM runtime for Jetson (on-device TRT engine builds —
same house style as this repo's bare-TRT detector). vLLM's ModelOpt backend
rejects W4A16_AWQ anyway, and transformers can't load it (GPTQ-packed
shapes); the LLM graph uses a custom `Int4GroupwiseGemmPluginV2`, so stock
ONNX Runtime is out too. The card is unusually rigorous (byte-for-byte
tensor verification, McNemar stats, a corrected broken-upload note,
honest limitations) — credible work, still a week-old community artifact
with 157 downloads.

**Quality evidence and its limits.** INT4 ≈ BF16 on 1,442 spatial items
*after re-fitting a per-precision distance constant k* (1.155→1.21); grounded
detection 9–10/12 vs 0–1/12 for an unnamed incumbent VLM, 0/14 false
triggers — **but**: measured on synthetic warehouse scenes / 24 real USAR
frames, partly on a DGX B300 with engine-per-SM transfer un-reconciled;
**calibrated on 198 indoor search-and-rescue rover frames — outdoor road
scenes are unmeasured** (AWQ activation ranges are calibration-shaped);
bf16 source judged "not a reliable spatial reasoner"; 72% left-answer
directional prior; thinking must be ON for structured output (thinking-off
halved JSON parse rates — relevant to our 150-token direct-answer contract).

**The new gate — JetPack.** Edge-LLM's official support matrix lists Jetson
Orin at **JetPack 7.2 / CUDA 13** (FP16/INT8/INT4 only — no FP8/FP4 on
Orin). This box is **JetPack 6.2.2 / CUDA 12.6 / TRT 10.3**; whether v0.10.1
builds and runs on JP 6.2 is unverified, and the CUDA-13 cuteDSL INT4
plugin makes it doubtful. A JP 6.2→7.2 upgrade is a major system change
(rulebook: ask-first) **with a known hardware caveat for this project**: a
JP7/L4T R39.2 report of the 40-pin UART1 TX pad not driving (NVIDIA forum
373290 — already flagged in umwelt.md Part 1.1 for exactly the LiDAR UART
path). Community check (2026-09-18): **don't, yet** — JP7.2 drops
**SD-card boot images entirely** (official notice: "Starting with JetPack
7.2, SD Card images are no longer supported" — fatal for this box's
SD-boot/NVMe-rootfs design; would force a boot-medium migration), flash
failures reported on this exact dev kit (forum 373809, "crashed on pass 2"),
an Orin NX user rolling back over CUDA 13.2 macro removals breaking builds
("just don't. Give it a few months" — r/JetsonNano), and guide authors
warning "one wrong step and you can brick your Orin". A JP7 upgrade also
orphans the pinned r36.4 vLLM container (known-good dies; re-validate
everything) and every TRT engine on /ssd (per-version plans). Verdict:
revisit only when umwelt's Part 6.6 value test shows the VLM is the
bottleneck AND the SAR-calibrated INT4 passes a driving eval — and treat
it as a full re-bring-up (new boot medium), not an upgrade.

**Revised standing.** Cosmos3-Edge moves from "hardest-blocked" to the most
deployment-ready candidate on paper — measured Orin Nano numbers, memory
that fits co-residency with margin, a runtime aligned with this repo's
philosophy — behind two gates: (1) driving-domain quality at INT4 with SAR
calibration is a pure unknown, answerable only by our own Part 6.6 value
test; (2) the JetPack 7.2 question, which makes it a *next-major-system-
upgrade* decision, not a drop-in. Keep Reason2-2B deployed either way; put
this on the watch list with the JP upgrade as the trigger.

## Addendum 4 — three-month recheck of the Cosmos watch items (2026-12-12)

**Watch item delivered: `nvidia/Cosmos3-Edge-FP8` (2026-11-12).** Official FP8
variant of the full model — diffusion tower 3.92 GB + VAE 1.41 GB + vision
encoder 0.98 GB = 6.36 GB, served via vLLM / **vLLM-Omni**. Reasoner quality
is FP8-neutral (card's own table: Driving 62.50 → 62.38, General 56.56 →
58.10 — the BF16 Driving figure also moved to 62.5 vs the 61.8 we
vision-transcribed in September; the Nov refresh re-benchmarked). Aimed at
FP8-capable hardware; **irrelevant to Orin Nano directly** (SM 8.7, no FP8 —
same memory-not-throughput caveat as our Reason2-2B FP8).

**The interesting soft signal in the FP8 card:** an official performance row
for **Jetson AGX Orin — reasoner 41.46 tok/s, TTFT 817.8 ms, "FP8 vLLM"**.
NVIDIA is now running Cosmos3-Edge on Orin-class hardware in their own
benchmarks, via vLLM-Omni (a separate project from mainline vLLM, versioned
independently — v0.34.0 / v0.35.0rc1 exist, with amd64+**arm64** containers
on Docker Hub; `vllm/vllm-openai:cosmos3` also has arm64, 8.9 GB).

**But the Jetson container wall is unchanged:** ghcr `nvidia-ai-iot/vllm`
still tops out at **0.19.0** for both r36 (JetPack 6) and r38 (JetPack 7)
families — re-verified 2026-12-12 via the registry API. No tegra build of
vLLM-Omni exists (no `nvidia-ai-iot/vllm-omni` package; Docker Hub arm64 is
SBSA-class, not tegra). So on our box: no new vLLM path, still.

**Everything else from September, rechecked:**
- `ubr-physical-ai/Cosmos3-Edge-INT4-AWQ`: **unchanged since 2026-09-11** —
  no driving-domain eval ever materialized; the org moved on to robot-policy
  fine-tunes (libero10, Unitree G1 runs).
- Standalone `Cosmos3-Edge-Reasoner` repo: still absent from the nvidia org.
- Family growth is on the **generation/policy axis** (Cosmos3-Super
  Text2Image/Image2Video + 4-Step, Nano-Sim/Transfer-Auto, Policy-DROID
  refreshes, Cosmos3-H-Embodied-Nano, all Oct–Dec 2026) — nothing new in the
  small-reasoner-for-edge slot.
- **JetPack 7 gate:** 7.2.1 is out; community workarounds exist for the
  QSPI/SD-boot failures and a `serial-tegra` UART DMA bug (jetsonhacks
  jetson-orin-uart), but SD-card boot images remain unsupported — the gate
  for this SD-boot box is unchanged (still a full re-bring-up).

**Verdict: no change.** Reason2-2B stays deployed; nothing new is runnable on
this box today. Refined watch items: (1) a **tegra/Jetson build of
vLLM-Omni** (now the most plausible route to Cosmos3-Edge on Orin, given
NVIDIA's own AGX Orin numbers); (2) Edge-LLM gaining JP6 support or the INT4
artifact gaining any driving eval; (3) the JetPack 7 maturation triggers from
Addendum 3.

Full agent reports with per-claim URLs are in the session that produced this
note (2026-09-18); this file carries the conclusions and the load-bearing
numbers only.

## Addendum 5 — Alpamayo 2 Edge for robotics: the small release exists (2026-12-14)

**Resolves Addendum 2's Alpamayo row** ("10B only … watch for a small
release"). Source: NVIDIA technical blog, *Enable reasoning-based robotic
navigation with NVIDIA Alpamayo* (2026-12-03,
<https://developer.nvidia.com/blog/enable-reasoning-based-robotic-navigation-with-nvidia-alpamayo/>).
**Primary-sourced from the post only**; the model card and repos are not read
yet, so memory figures and supported runtimes are unknown.

- **`nvidia/Alpamayo2-Edge-Robotics`**: 2B reasoning VLA, **Cosmos 3 Edge
  backbone + action expert** (flow matching, 10-step Euler sampler, 6
  trajectory candidates). Driving sibling: `nvidia/Alpamayo2-Edge`.
- **Contract:** in, up to 4 cameras + frame history + a language instruction;
  out, **8 waypoints × (x, y, yaw)** in the body frame, executed by an external
  motion controller. Not a text describer: Chain-of-Causation is a training
  option, not the robot output.
- **Code:** `NVlabs/alpamayo2-edge-robotics` (inference, VLN-CE closed-loop
  eval, sample Unitree G1 data in LeRobot format — poses and waypoints, no
  images); `NVlabs/alpamayo-recipes` (robotics SFT, driving SFT, MoE,
  Edge-LLM acceleration).
- **Metrics:** VLN success rate; minADE@6 / minFDE@6 for trajectories.
- **Deploy target:** Jetson Thor via the Edge-LLM acceleration recipe. Orin is
  not mentioned.

**Fit on this box (derived, not measured):** it rides the Cosmos3-Edge
backbone and deploys through Edge-LLM, so it inherits Addendum 4's wall — no
tegra vLLM-Omni build, Edge-LLM not on JetPack 6. Not runnable here today.
It also cannot drop into the Part 6 client: it emits waypoints, not answers.

**Verdict: Reason2-2B stays deployed.** What changes is the project's target:
Alpamayo's output contract (8 × (x, y, yaw), scored by minADE/minFDE) becomes
the format for Umwelt's shadow-mode predictions of tracked objects, scored
against the LiDAR tracks (README, *From Alpamayo to Umwelt*). Watch items:
(1) the model card's memory and runtime facts; (2) Edge-LLM on JetPack 6, or
a JetPack 7 bring-up of this box (Addendum 4's gate); (3) a quantized
checkpoint.
