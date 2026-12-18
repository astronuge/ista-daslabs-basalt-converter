#!/usr/bin/env bash
#
# Convert an ISTA-DASLab Qwen4-35B-A3B GSQ-RCO GGUF into a Basalt (.basalt) pack.
#
#   ./convert_to_basalt.sh                  # IQ3_S + Q8_0 n-gram table (~80 GB disk)
#   NGRAM=bf16 ./convert_to_basalt.sh       # lossless BF16 n-gram table (~115 GB disk)
#   QUANT=Q3_K ./convert_to_basalt.sh       # any other build in the same repo
#   WORK=/path ./convert_to_basalt.sh       # downloads + pack land somewhere else
#
# CPU-only.  Produces one .basalt pack (main weights + n-gram table + vision tower
# + DFlash 2 drafter) that `basalt serve` runs on an NVIDIA Blackwell GPU.
#
# Verified against basalt @ c35dbae (jesdga95/basalt): the --gguf route of
# tools/convert/convert.py keeps every tensor of this build byte-for-byte; the
# engine has kernels for all of its types (expert IQ3_S/IQ3_XXS/IQ2_*/IQ1_M/Q4_K,
# dense IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0, head Q6_K, PLE BF16/Q8_0).
# IQ3_S and Q3_K are converted and verified end-to-end with this script.
set -euo pipefail

QUANT="${QUANT:-IQ3_S}"                  # IQ2_S | IQ3_S | IQ3_XXS | Q2_K_XL | Q3_K | Q3_K_XL | Q3_K_XXS | Q4_K_S
NGRAM="${NGRAM:-q8_0}"                   # q8_0 (21.8 GB) or bf16 (41.0 GB, lossless)
WORK="${WORK:-$PWD/work}"
REPO="${REPO:-$WORK/basalt}"
NAME="${NAME:-Qwen4-35B-A3B GSQ-RCO ${QUANT}}"
MODEL_REPO="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
# any DFlash2DraftModel repo works, e.g. incoai/Qwen4-35B-A3B-DFlash2 (same config and tensors as RadixArk's)
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"

# The build IDs that exist in $MODEL_REPO (checked against its file listing);
# a typo would otherwise only surface deep inside the download step.
BUILDS="IQ2_S IQ3_S IQ3_XXS Q2_K_XL Q3_K Q3_K_XL Q3_K_XXS Q4_K_S"
case " $BUILDS " in
    *" $QUANT "*) ;;
    *) echo "unknown QUANT=$QUANT -- builds in $MODEL_REPO: $BUILDS" >&2; exit 1 ;;
esac

say()  { printf '\n=== %s\n' "$*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "missing: $1 -- $2" >&2; exit 1; }; }

need git "install git"
need uv  "curl -LsSf https://astral.sh/uv/install.sh | sh"

hf_dl() {
    if command -v hf >/dev/null 2>&1; then
        command hf "$@"
    elif command -v uvx >/dev/null 2>&1; then
        uvx --from huggingface_hub hf "$@"
    else
        echo "need the Hugging Face CLI: pip install -U huggingface_hub  (or: uv tool install huggingface_hub)" >&2
        exit 1
    fi
}

# --- preflight -----------------------------------------------------------------
case "$NGRAM" in
    q8_0) need_gb=80;  ram_gb=22 ;;
    bf16) need_gb=115; ram_gb=42 ;;
    *) echo "NGRAM must be q8_0 or bf16" >&2; exit 1 ;;
esac

mkdir -p "$WORK"
avail_gb=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')
if [ "${avail_gb:-0}" -lt "$need_gb" ]; then
    echo "not enough disk: ${avail_gb}G free at $WORK, ~${need_gb}G needed (set WORK= to another filesystem)" >&2
    exit 1
fi

MAIN="$WORK/gguf/Qwen4-35B-A3B-GSQ-RCO-${QUANT}-00001-of-00002.gguf"
PACK="$WORK/Qwen4-35B-A3B-GSQ-RCO-${QUANT}.basalt"
if [ -e "$PACK" ]; then
    echo "$PACK already exists; remove it (or set WORK= elsewhere) to re-convert" >&2
    exit 1
fi

# --- Basalt source tree + converter environment ---------------------------------
say "Basalt source tree"
if [ ! -d "$REPO/.git" ]; then
    git clone --depth 1 https://github.com/jesdga95/basalt.git "$REPO"
fi

say "Python environment for the converter"
(cd "$REPO" && uv sync)

# --- downloads -------------------------------------------------------------------
NGRAM_FILE="Qwen4-35B-A3B-ngram-$(echo "$NGRAM" | tr 'a-z' 'A-Z').gguf"
SHARD2="$WORK/gguf/Qwen4-35B-A3B-GSQ-RCO-${QUANT}-00002-of-00002.gguf"

# The n-gram table is shard 2 of the split model, and it is the same file for
# every build (the GGUF repo stores it once under ngram/).  If a shard 2 from an
# earlier build is already on disk and it is the variant we want, reflink it
# (btrfs: instant, no extra space) instead of re-downloading ~22 GB.  The
# variant of the table on disk is recorded in ngram.variant.
if [ ! -e "$SHARD2" ] && [ "$(cat "$WORK/gguf/ngram.variant" 2>/dev/null)" = "$NGRAM" ]; then
    prev=$(find "$WORK/gguf" -maxdepth 1 -name 'Qwen4-35B-A3B-GSQ-RCO-*-00002-of-00002.gguf' -print -quit)
    if [ -n "$prev" ]; then
        say "Reusing the shared $NGRAM n-gram table from $(basename "$prev")"
        cp --reflink=always "$prev" "$SHARD2" || cp "$prev" "$SHARD2"
    fi
fi

DL_FILES=("Qwen4-35B-A3B-GSQ-RCO-${QUANT}-00001-of-00002.gguf" "mmproj-Qwen4-35B-A3B-BF16.gguf")
[ -e "$SHARD2" ] || DL_FILES+=("ngram/${NGRAM_FILE}")
say "Downloading $MODEL_REPO ($QUANT, n-gram $NGRAM)"
hf_dl download "$MODEL_REPO" "${DL_FILES[@]}" --local-dir "$WORK/gguf"

say "Downloading DFlash 2 drafter ($DRAFTER_REPO)"
hf_dl download "$DRAFTER_REPO" --local-dir "$WORK/dflash2"

# The converter finds the n-gram table as shard 2 by name.
if [ -e "$WORK/gguf/ngram/${NGRAM_FILE}" ] && [ ! -e "$SHARD2" ]; then
    mv "$WORK/gguf/ngram/${NGRAM_FILE}" "$SHARD2"
    echo "$NGRAM" > "$WORK/gguf/ngram.variant"
fi

# --- convert ---------------------------------------------------------------------
PY="$REPO/.venv/bin/python"
CONV="$REPO/tools/convert/convert.py"
MMPROJ="$WORK/gguf/mmproj-Qwen4-35B-A3B-BF16.gguf"

# --compat-bf16 is required for this build: its hyper-connection matrices are
# stored Q8_0, the engine reads them as BF16 (small tensors, negligible loss).
say "Dry run (section plan, writes nothing)"
"$PY" "$CONV" --dry-run --gguf "$MAIN" --mmproj "$MMPROJ" --compat-bf16 \
    --out "$PACK" --name "$NAME"

say "Converting to $PACK"
"$PY" "$CONV" --gguf "$MAIN" --mmproj "$MMPROJ" --compat-bf16 \
    --out "$PACK" --name "$NAME"

say "Verifying the pack against the source GGUF"
"$PY" "$CONV" --verify "$PACK" --gguf "$MAIN"

# The GGUF's own MTP layer (blk.40) is dropped by the converter for qwen4exp by
# design; drafting comes from the DFlash 2 section attached here instead.
say "Attaching the DFlash 2 drafter"
rm -rf "$WORK/undo-drafter"
"$PY" "$CONV" --drafter "$WORK/dflash2" --into "$PACK" --undo-dir "$WORK/undo-drafter"

# --- done ------------------------------------------------------------------------
say "Done"
cat <<EOF
Pack: $PACK  ($(du -h "$PACK" | cut -f1))

Serve it on a Blackwell GPU machine (build the engine once, from $REPO):
  cmake --workflow --preset release
  bin/basalt serve $PACK --kv int8 --max-context 131072 --ple-io direct --vision dynamic

Notes:
  * The engine MUST carry the native-dense fix (native-dense-fix.patch at the
    project root; it is already applied in $REPO).  Without it the pack fails
    three times over: at load ("native dense: incompatible matrix
    blk.N.attn_k.weight" -- the BF16 attn_k/attn_v must be served from the
    source, not the arena), at decode (plane_ptrs rejects the source-served
    tensors), and at prefill ("dequant: unsupported type 30 or shape 512 x
    2048" -- the prefill GEMM has no BF16 path; the patch widens BF16 weights
    to FP16 in the product scratch).  A fresh clone of jesdga95/basalt needs
    `git apply native-dense-fix.patch` first.
  * --ple-io direct reads the n-gram table from disk as needed; --ple-io ram locks
    the whole table in RAM (~${ram_gb}G free) for faster PLE access.
  * At startup the engine logs one line per expert-format group, e.g.
    "experts IQ3_S/IQ3_S, layers 2-39: decode grouped kernels, prefill ...".
    Layers whose down-projection is not in the tail's format list (IQ3_S / Q3_K /
    Q2_K down) decode on the grouped kernels -- still fully on GPU, just not the
    device-planned tail that Q4_K/IQ4_NL/Q2_0-down packs can use.
  * The mtp-patch/ files in the GGUF repo are for llama.cpp only; Basalt does not
    use them.  To undo the drafter: convert.py --roll-back --into $PACK --undo-dir $WORK/undo-drafter
EOF
