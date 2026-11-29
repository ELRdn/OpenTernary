#!/usr/bin/env bash
# P1 baseline on m1-dev-v1, Vulkan (9070 XT only), ngl=99.
set -euo pipefail
R=/e/OpenTernary/runs/gemma4-ptq-landscape-001
M=/e/OpenTernary/runs/gemma4-qat-q4km-baseline-20260927-001
export PATH="/e/OpenTernary/tools/llama-c9064dde-vulkan/bin:$PATH" GGML_VK_VISIBLE_DEVICES=0 OT_N_GPU_LAYERS=99
S=$R/tools/score_gguf_kl_vk.exe
REF=$R/ref-logits
mkdir -p $REF
cd $R/p1-baseline
for L in en ja; do
  IDS=$R/p1-dev/ids_$L.txt
  t=$(date +%s); $S $M/gemma4-e2b-qat-bf16.gguf $IDS --save $REF/bf16_$L.otlg > bf16_save_$L.json 2> bf16_save_$L.log; echo "bf16 save $L $(( $(date +%s)-t ))s"
  t=$(date +%s); $S $M/gemma4-e2b-qat-bf16.gguf $IDS --ref $REF/bf16_$L.otlg bf16_self_$L.f32 > bf16_self_$L.json 2> bf16_self_$L.log; echo "bf16 self $L $(( $(date +%s)-t ))s"
  for rep in r1 r2; do
    t=$(date +%s); $S $M/gemma4-e2b-qat-Q4_K_M.gguf $IDS --ref $REF/bf16_$L.otlg q4km_${L}_$rep.f32 > q4km_${L}_$rep.json 2> q4km_${L}_$rep.log; echo "q4km $L $rep $(( $(date +%s)-t ))s"
  done
done
echo ALL_DONE
