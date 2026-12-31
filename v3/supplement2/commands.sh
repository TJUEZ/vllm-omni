#!/bin/bash
# Second supplement to v3. Same commit (9b75bfb1f8cc0633dd5c724d58427f615f7e6ff2,
# tree c7cdd449d6098ce13e6c460b9b759011527bf140), same image and weights.
# Question: do the A2 deployment's graph settings cause the garbling heard in long
# speech replies? Two deployments with the SAME placement are compared, one eager
# and one with the A2 file's graph settings.
# <weights>, <data>, <work> and <results> are local paths.

MODEL=<weights>/MiniCPM-o-5_5
PORT=18099

############ container - two cards only ############
# Physical cards 0 and 3. Another job was using physical 1 and 2 throughout, so
# only 0 and 3 are mounted and only those two can be touched. With explicit
# --device mounts, ASCEND_RT_VISIBLE_DEVICES uses logical indices, so logical 0
# and 1 are physical 0 and 3.
docker run -d --name mcpo55-v3t --network host --ipc host --shm-size 64g \
  --device /dev/davinci0 --device /dev/davinci3 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v <work>:/work -w /work -e ASCEND_RT_VISIBLE_DEVICES=0,1 \
  -e HF_HOME=/work/hfcache -e HF_HUB_OFFLINE=1 \
  quay.io/atlas-ci/vllm-ascend:v0.36.0 sleep infinity
# Install exactly as ../commands.sh.
# Check inside the container: `npu-smi info -l` reports Total Count 2, NPU ID 0 and
# NPU ID 3, and torch.npu.device_count() == 2.

############ servers ############
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_TARGET_DEVICE=npu
export LD_PRELOAD=libjemalloc.so.2
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn

# A "default" - the upstream file, unchanged. Eager everywhere; Thinker TP2 on
# logical 0,1, Talker on logical 0, one Code2Wav replica on logical 1.
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_5_5.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800
#   -> logs/serve_default.log, hbm/serve_default.txt

# G "graphs" - the same placement with the A2 file's graph settings
# (config/p2_default_graphs.yaml, copied next to the packaged deploy files so its
# "base_config: minicpmo_5_5.yaml" resolves): Thinker and Talker FULL_DECODE_ONLY
# with capture sizes 1,2,4,8,16, and Code2Wav NPU CFM graphs with buckets 1,2,4,8.
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/p2_default_graphs.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800
#   -> logs/serve_graphs.log, hbm/serve_graphs.txt

# HBM sampled every 2 s on the HOST, for all four of cards 0-3, so that cards 1 and
# 2 can be shown to be untouched. Columns:
#   unix_time hbm_mb_card0 hbm_mb_card1 hbm_mb_card2 hbm_mb_card3
while true; do
  echo "$(date +%s) $(npu-smi info | grep -o '[0-9]* */ *65536' | head -4 | awk '{printf "%s ", $1}')"
  sleep 2
done

############ R1 and R4 - single requests, sequential ############
# R1 is the item-d request from ../supplement/commands.sh step 4, sent twice per
# server. R4 is the same request shape with a different user message. Neither has a
# system prompt and neither asks the model to read anything aloud.
#   POST /v1/chat/completions
#   {
#     "model": "<weights>/MiniCPM-o-5_5",
#     "messages": [{"role": "user", "content": "<R1: the 123-word harbour passage |
#                                                R4: the story request below>"}],
#     "modalities": ["text", "audio"],
#     "stream": false,
#     "max_tokens": 2048,
#     "chat_template_kwargs": {"enable_thinking": false, "use_tts_template": true}
#   }
# R4 user message, verbatim:
#   Tell me a short story about an old railway station that becomes a library. Use
#   about two hundred words of plain sentences, with no lists, headings or other
#   formatting.
# -> r1_<cfg>_<k>_{request,response}.json, r1_<cfg>_<k>_returned_text.txt, r1_<cfg>_<k>.opus
#    and the same for r4_<cfg>_1

############ R2 - the 245-word plain read through the benchmark ############
# meta_longstation.lst holds three identical rows. Columns 1-3 are copied verbatim
# from utt0000 of ../supplement/../prompts/meta_long_utterance.lst; only the target
# text is replaced, with the 245-word railway-station passage.
export SEED_TTS_WER_SAVE_AUDIO_DIR=<results>/quality/r2_$CFG/audio
export SEED_TTS_EVAL_DEVICE=cpu SEED_TTS_SIM_EVAL=0 SEED_TTS_UTMOS_EVAL=0
export SEED_TTS_HF_WHISPER_MODEL=<weights>/whisper-large-v3
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32      # CPU threads only; does not change WER
vllm bench serve --omni --model $MODEL --host 127.0.0.1 --port $PORT \
  --dataset-name seed-tts --dataset-path <data>/longstation --seed-tts-locale en \
  --backend openai-chat-omni --endpoint /v1/chat/completions \
  --num-prompts 3 --max-concurrency 1 --request-rate inf --no-oversample --disable-shuffle \
  --trust-remote-code --omni-fail-fast-on-timeout --num-warmups 2 \
  --extra-body '{"modalities":["text","audio"],"chat_template_kwargs":{"enable_thinking":false,"use_tts_template":true}}' \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_duration,audio_underrun \
  --metric-percentiles 50,95,99 --print-stage \
  --seed-tts-wer-eval --seed-tts-wer-save-items \
  --save-result --result-dir <results>/quality/r2_$CFG --result-filename r2_${CFG}.json \
  | tee <results>/quality/r2_$CFG/r2_${CFG}.txt

############ transcription of R1 and R4 (optional, done here) ############
# whisper-large-v3, float32 on CPU, long-form sequential decoding with timestamps,
# not hard 30 s windows:
#   feats = processor(audio_16k, sampling_rate=16000, return_tensors='pt',
#                     truncation=False, padding='longest', return_attention_mask=True)
#   ids   = model.generate(feats.input_features, attention_mask=feats.attention_mask,
#                          return_timestamps=True, language='en', task='transcribe')
# -> asr_long_items.json
