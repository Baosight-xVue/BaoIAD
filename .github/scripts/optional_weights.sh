#!/usr/bin/env bash
# Fetch the public checkpoints required by the CPU model tests.
set -euo pipefail

fetch_weight() {
    local file=$1 digest=$2 url=$3
    if ! printf '%s  %s\n' "$digest" "$file" | shasum -a 256 -c - >/dev/null 2>&1; then
        mkdir -p "$(dirname "$file")"
        curl --fail --location --silent --show-error --retry 3 --max-time 600 \
            --output "$file.part" "$url"
        printf '%s  %s\n' "$digest" "$file.part" | shasum -a 256 -c -
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | shasum -a 256 -c -
}

clip=vit_b_16_plus_240-laion400m_e32-699c4b84.pt
dino=dinov2_vitb14_reg4_pretrain.pth
fetch_weight "pretrained/open_clip/$clip" \
    699c4b843885d82733517f36f0911d7e1b360bcc1314dda81d8c56c76fe9524d \
    "https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/$clip"
fetch_weight "pre_trained/$dino" \
    73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71 \
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/$dino"
fetch_weight "${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints/resnet18-f37072fd.pth" \
    f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec \
    "https://download.pytorch.org/models/resnet18-f37072fd.pth"
