#!/bin/bash
# Supplement to v3. Same commit (9b75bfb1f8cc0633dd5c724d58427f615f7e6ff2, tree
# c7cdd449d6098ce13e6c460b9b759011527bf140), same image, weights, reference voice,
# prompts and benchmark flags as ../commands.sh unless stated below.
# <weights>, <data>, <work> and <results> are local paths.

MODEL=<weights>/MiniCPM-o-5_5
PORT=18099

# Container and install: exactly as ../commands.sh. Container name mcpo55-v3s.

############ repository environment report ############
# Run from the root of the tested checkout, inside the container, cards 0-3 visible.
python3 collect_env.py            # -> collect_env.txt

############ servers ############
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_TARGET_DEVICE=npu
export LD_PRELOAD=libjemalloc.so.2
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn

# C "a2" - steps 1 and 2            -> logs/serve_a2.log, hbm/serve_a2.txt
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_5_5_a2.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800

# A "default" - step 3              -> logs/serve_default.log, hbm/serve_default.txt
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_5_5.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800

# C again - only for the step 4 long-utterance reproduction
#                                   -> logs/serve_a2_repro.log, hbm/serve_a2_repro.txt

# HBM sampled every 2 s for the whole lifetime of each server; same loop as ../commands.sh.

############ step 1 - long utterance with audio (configuration C) ############
# Performance-only runs, identical flags to v3 step 5d   -> bench/long_a2_c*_perf.*
vllm bench serve --omni --model $MODEL --host 127.0.0.1 --port $PORT \
  --dataset-name seed-tts --dataset-path <data>/longutt --seed-tts-locale en \
  --backend openai-chat-omni --endpoint /v1/chat/completions \
  --num-prompts $N --max-concurrency $C --request-rate inf --no-oversample --disable-shuffle \
  --trust-remote-code --omni-fail-fast-on-timeout --num-warmups 2 \
  --extra-body '{"modalities":["text","audio"],"chat_template_kwargs":{"enable_thinking":false,"use_tts_template":true}}' \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_duration,audio_underrun \
  --metric-percentiles 50,95,99 --print-stage \
  --save-result --result-dir <results>/bench --result-filename ${TAG}.json \
  | tee <results>/bench/${TAG}.txt
# (C,N,TAG) = (1,3,long_a2_c1_n3_perf) and (8,8,long_a2_c8_n8_perf)

# The same two runs again with the WER evaluation and saved audio
#                                   -> quality/long_a2_c1_n3_wer/, quality/long_a2_c8_n8_wer/
export SEED_TTS_WER_SAVE_AUDIO_DIR=<results>/quality/$TAG/audio
export SEED_TTS_EVAL_DEVICE=cpu SEED_TTS_SIM_EVAL=0 SEED_TTS_UTMOS_EVAL=0
export SEED_TTS_HF_WHISPER_MODEL=<weights>/whisper-large-v3
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32      # CPU threads only; does not change WER
# ... same vllm bench serve line, plus:
#     --seed-tts-wer-eval --seed-tts-wer-save-items
# (C,N,TAG) = (1,3,long_a2_c1_n3_wer) and (8,8,long_a2_c8_n8_wer)

############ steps 2 and 3 - paired quality ############
# Identical to v3 step 4 except --num-prompts. Run on server C (step 2) and on
# server A (step 3). TAG in {a2_n160, a2_n40_retest, default_n160, default_n40_retest}.
export SEED_TTS_WER_SAVE_AUDIO_DIR=<results>/quality/$TAG/audio
export SEED_TTS_EVAL_DEVICE=cpu SEED_TTS_SIM_EVAL=0 SEED_TTS_UTMOS_EVAL=0
export SEED_TTS_HF_WHISPER_MODEL=<weights>/whisper-large-v3
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
vllm bench serve --omni --model $MODEL --host 127.0.0.1 --port $PORT \
  --dataset-name seed-tts --dataset-path <data>/seedtts-local --seed-tts-locale en \
  --backend openai-chat-omni --endpoint /v1/chat/completions \
  --num-prompts $N --max-concurrency 8 --request-rate inf --no-oversample --disable-shuffle \
  --trust-remote-code --seed 0 --omni-fail-fast-on-timeout --num-warmups 2 \
  --extra-body '{"modalities":["text","audio"],"chat_template_kwargs":{"enable_thinking":false,"use_tts_template":true}}' \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_duration,audio_underrun \
  --metric-percentiles 50,95,99 --print-stage \
  --seed-tts-wer-eval --seed-tts-wer-save-items \
  --save-result --result-dir <results>/quality/$TAG --result-filename ${TAG}.json \
  | tee <results>/quality/$TAG/${TAG}.txt
# N = 160 for the full set, 40 for the exact repeat of the v3 step 4 run.

############ step 4 - transcribe the v3 functional outputs ############
# whisper-large-v3, float32 on CPU, torch.set_num_threads(32), over the original
# WAVs from v3 (functional/a, b, c, d_long_utterance). Language forced: en for
# a, c, d; zh for b, because b's returned text is Chinese. Audio longer than 30 s
# is cut into hard 30 s windows and the window transcripts joined.
#   WhisperProcessor.from_pretrained('<weights>/whisper-large-v3')
#   WhisperForConditionalGeneration.from_pretrained(..., torch_dtype=torch.float32)
#   model.generate(input_features, attention_mask=..., language=LANG,
#                  task='transcribe', max_new_tokens=440)
# -> asr.txt, functional/asr_items.json

# The exact request that produced v3's functional/d_long_utterance.wav. It is a
# plain chat turn carrying the 123-word text as the user message, with no system
# prompt; the TTS chat template is on, but nothing instructs the model to read
# the text aloud. Reproduced here as functional/d_long_repro.*:
#   POST /v1/chat/completions
#   {
#     "model": "<weights>/MiniCPM-o-5_5",
#     "messages": [{"role": "user", "content": "<the 123-word text>"}],
#     "modalities": ["text", "audio"],
#     "stream": false,
#     "max_tokens": 2048,
#     "chat_template_kwargs": {"enable_thinking": false, "use_tts_template": true}
#   }
# The benchmark path differs: the seed-tts dataset builds a TTS prompt from the
# meta.lst row (prompt text + reference wav + target text), which is what makes
# the model read the target text instead of replying to it.
