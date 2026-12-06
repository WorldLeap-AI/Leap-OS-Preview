#!/usr/bin/env bash
# Download generic depth / multi-view models from hf-mirror, file by file (tree listings return 429). No token.
# Logged in README.md (name, source, size). Weights live under /root/robodojo/skills/weights/<name>/.
set -u
W=/root/robodojo/skills/weights; H=https://hf-mirror.com
get() { # repo local_dir file
  mkdir -p "$W/$2"; out="$W/$2/$3"; mkdir -p "$(dirname "$out")"
  if [ -s "$out" ] && [ ! -e "$out.part" ]; then echo "have $out"; return 0; fi
  echo "$(date +%T) get $1/$3"; touch "$out.part"
  curl -sL --retry 5 --retry-delay 10 -C - -o "$out" "$H/$1/resolve/main/$3" && rm -f "$out.part" && echo "$(date +%T) done $out $(du -h "$out" | cut -f1)" || echo "FAILED $1/$3"
}
for f in config.json preprocessor_config.json README.md model.safetensors; do get depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf depth_anything_v2_metric_indoor_large $f; done
for f in config.json preprocessor_config.json README.md model.safetensors; do get apple/DepthPro-hf depthpro $f; done
if [ ! -d $W/vggt_src/.git ]; then git clone --depth 1 https://github.com/facebookresearch/vggt $W/vggt_src > $W/vggt_git.log 2>&1 && echo "vggt src cloned" || echo "vggt clone FAILED"; fi
for f in config.json README.md model.safetensors; do get facebook/VGGT-1B vggt_1b $f; done
echo "$(date +%T) all done"
