# Qwen4-35B-A3B GSQ-RCO → Basalt

Converts the [ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
quantizations into `.basalt` packs for the [jesdga95/basalt](https://github.com/jesdga95/basalt)
engine, served on NVIDIA Blackwell GPUs.

## What's in this repo

| File | Purpose |
|---|---|
| `convert_to_basalt.sh` | CPU-only conversion: downloads the source GGUF, n-gram table and DFlash 2 drafter, converts, verifies tensor-by-tensor against the source, attaches the drafter. |
| `native-dense-fix.patch` | Required patch for basalt — converter **and** engine fixes. See [Why the patch](#why-the-patch-is-required). |

All working data (the basalt clone, source GGUFs, packs — tens of GB) lives in
`work/` and is git-ignored.

## Why the patch is required

This build stores `attn_k`/`attn_v` as BF16, and the engine serves them
natively from the source GGUF (its verify path requires native K/V). Upstream
basalt as of `4a51298` cannot handle BF16 native tensors end-to-end — without
the patch a converted pack fails three times over:

1. **Load** — the converter wrote the BF16 attn_k/v as arena pool rows:
   `native dense: incompatible matrix blk.N.attn_k.weight`
2. **Decode** — `plane_ptrs` rejects source-served (shape-only) tensors:
   fails on the first token (`the planes add up to 0 B`)
3. **Prefill** — the native GEMM has no BF16 path:
   `dequant: unsupported type 30 or shape 512 x 2048`

The patch fixes all three: the converter writes engine-eligible BF16 tensors as
native rows; the engine gains a native escape in `plane_ptrs` (decode) and
widens BF16 weights to FP16 in the prefill product scratch
(`Gemm::native` / `Gemm::native_bf16`).

**Patch base:** jesdga95/basalt @ `4a51298`. On a newer master use
`git apply --3way`, or `git checkout 4a51298` first for an exact match.

## Convert (CPU-only machine)

Requirements: ~80 GB free disk (q8_0 n-gram table; ~115 GB for `NGRAM=bf16`),
`git`, and [`uv`](https://docs.astral.sh/uv/).

```sh
# 1. Basalt source tree -- the patch must be applied BEFORE converting,
#    it carries the converter-side fixes too.  The script clones if missing.
git clone https://github.com/jesdga95/basalt work/basalt
(cd work/basalt && git apply ../../native-dense-fix.patch)

# 2. Convert
./convert_to_basalt.sh                  # IQ3_S (default)
QUANT=Q3_K ./convert_to_basalt.sh       # IQ2_S | IQ3_S | IQ3_XXS | Q2_K_XL | Q3_K | Q3_K_XL | Q3_K_XXS | Q4_K_S
NGRAM=bf16 ./convert_to_basalt.sh       # lossless n-gram table (~115 GB disk)
WORK=/path ./convert_to_basalt.sh       # downloads + pack land somewhere else
```

Output: `work/Qwen4-35B-A3B-GSQ-RCO-<QUANT>.basalt` (~39 GB) — main weights +
n-gram table + vision tower + DFlash 2 drafter, verified tensor-by-tensor
against the source GGUF.

## Serve (Blackwell GPU machine)

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
git apply native-dense-fix.patch        # at 4a51298; newer master: git apply --3way
cmake --workflow --preset release
bin/basalt serve Qwen4-35B-A3B-GSQ-RCO-Q3_K.basalt \
    --kv int8 --max-context 131072 --ple-io direct --vision dynamic
```

Notes:

- `--ple-io direct` reads the n-gram table from disk as needed; `--ple-io ram`
  locks the whole table in RAM for faster PLE access.
- The `mtp-patch/` files in the GGUF repo are for llama.cpp only; Basalt does
  not use them (drafting comes from the attached DFlash 2 section).
- To undo the drafter: `convert.py --roll-back --into <pack> --undo-dir work/undo-drafter`.

## Verified

- IQ3_S and Q3_K converted and verified end-to-end with this script
  (Q3_K: 1022/1022 tensors byte-identical to the source, all section SHA-256s
  ok; DFlash 2 drafter attached).
- `native-dense-fix.patch` applies cleanly (forward and reverse) at `4a51298`.