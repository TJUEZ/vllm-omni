#!/bin/bash
# Exact commands used to produce the files in this directory.
# Run from the vLLM-Omni repository root at commit 9b75bfb1f8cc0633dd5c724d58427f615f7e6ff2.
# <weights>, <data>, <work> and <results> are local paths. The container mounts the
# work tree at /work and sees exactly four NPUs (physical cards 0-3) as logical 0-3.

MODEL=<weights>/MiniCPM-o-5_5
PORT=18099

############ container ############
docker run -d --name mcpo55-v3 --network host --ipc host --shm-size 64g \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v <work>:/work -w /work -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
  -e HF_HOME=/work/hfcache -e HF_HUB_OFFLINE=1 \
  quay.io/atlas-ci/vllm-ascend:v0.36.0 sleep infinity

############ install ############
apt-get install -y --no-install-recommends ffmpeg espeak-ng libglib2.0-0 libgomp1 libjemalloc2
pip install -r requirements/npu.txt
pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cpu torchcodec==1.0.0+cpu
pip install --no-deps 'step-audio2>=1.0.0' 'silero-vad==6.2.3'
pip install -e . --no-deps --no-build-isolation
pip install -r requirements/npu-test.txt

############ tests (step 2) ############
pytest -q tests/model_executor/models/minicpmo_5_5/test_duplex.py                        # logs/test_a_duplex_cpu.log

pytest -s -v tests/platforms/npu/test_minicpmo_5_5_code2wav.py \
             tests/platforms/npu/test_minicpmo_5_5_model_state.py \
       -m 'core_model and npu and A2 and cards_1' --run-level 'core_model'               # logs/test_b_platforms_a2.log

pytest -s -v tests/e2e/offline_inference/test_minicpmo_5_5.py \
             tests/e2e/online_serving/test_minicpmo_5_5.py \
       -m 'advanced_model and npu and A2 and omni and cards_4' --run-level 'full_model'  # logs/test_c_e2e_a2.log

pytest -q tests/buildkite/test_upload_pipeline.py                                        # logs/test_d_upload_pipeline.log

############ servers (step 3) ############
# Common environment for every serve below.
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_TARGET_DEVICE=npu
export LD_PRELOAD=libjemalloc.so.2
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn

# A  "default"  - the upstream file, unchanged; turn profile puts everything on cards 0 and 1
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_5_5.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800

# B  "a2_1rep"  - the A2 file with a single Code2Wav replica on device 3.
#                 config/a2_1rep.yaml is copied next to the packaged deploy files so that
#                 its "base_config: minicpmo_5_5_a2.yaml" resolves.
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/a2_1rep.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800

# C  "a2"       - the proposed file, as committed
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_5_5_a2.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800

# HBM sampled every 2 s for the whole lifetime of each server -> hbm/<config>.txt
# Columns: unix_time hbm_mb_card0 hbm_mb_card1 hbm_mb_card2 hbm_mb_card3
while true; do
  echo "$(date +%s) $(npu-smi info | grep -o '[0-9]* */ *65536' | head -4 | awk '{printf "%s ", $1}')"
  sleep 2
done

############ benchmark (step 3) ############
# N = 10 x concurrency. DATASET is <data>/seedtts-local for N <= 160,
# <data>/seedtts-local-x2 for N <= 320 and -x4 for N <= 640 (the same 160 rows cycled,
# because --no-oversample needs one dataset row per prompt).
vllm bench serve --omni --model $MODEL --host 127.0.0.1 --port $PORT \
  --dataset-name seed-tts --dataset-path $DATASET --seed-tts-locale en \
  --backend openai-chat-omni --endpoint /v1/chat/completions \
  --num-prompts $N --max-concurrency $C --request-rate inf --no-oversample --disable-shuffle \
  --trust-remote-code --omni-fail-fast-on-timeout --num-warmups 2 \
  --extra-body '{"modalities":["text","audio"],"chat_template_kwargs":{"enable_thinking":false,"use_tts_template":true}}' \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_duration,audio_underrun \
  --metric-percentiles 50,95,99 --print-stage \
  --save-result --result-dir <results>/bench --result-filename ${TAG}.json \
  | tee <results>/bench/${TAG}.txt
# TAG = <config>_c<C>_r<repeat>, for example a2_c32_r2.
# Long-utterance runs (step 5d) use --dataset-path <data>/longutt with
# TAG long_a2_c1_n3 (C=1 N=3) and long_a2_c8_n8 (C=8 N=8).

############ paired quality (step 4) ############
# One extra run per configuration over the same first 40 prompts with the same seed.
export SEED_TTS_WER_SAVE_AUDIO_DIR=<results>/quality/$CFG/audio
export SEED_TTS_EVAL_DEVICE=cpu SEED_TTS_SIM_EVAL=0 SEED_TTS_UTMOS_EVAL=0
export SEED_TTS_HF_WHISPER_MODEL=<weights>/whisper-large-v3
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32          # CPU threads only; does not change WER
vllm bench serve --omni --model $MODEL --host 127.0.0.1 --port $PORT \
  --dataset-name seed-tts --dataset-path <data>/seedtts-local --seed-tts-locale en \
  --backend openai-chat-omni --endpoint /v1/chat/completions \
  --num-prompts 40 --max-concurrency 8 --request-rate inf --no-oversample --disable-shuffle \
  --trust-remote-code --seed 0 --omni-fail-fast-on-timeout --num-warmups 2 \
  --extra-body '{"modalities":["text","audio"],"chat_template_kwargs":{"enable_thinking":false,"use_tts_template":true}}' \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_duration,audio_underrun \
  --metric-percentiles 50,95,99 --print-stage \
  --seed-tts-wer-eval --seed-tts-wer-save-items \
  --save-result --result-dir <results>/quality/$CFG --result-filename quality_${CFG}_c8_n40.json \
  | tee <results>/quality/$CFG/quality_${CFG}_c8_n40.txt

############ functional outputs (step 5, configuration C) ############
# a) streaming text-to-speech. Audio arrives as chat.completion.chunk events whose
#    top-level "modality" is "audio" and whose delta.content holds base64 WAV bytes.
#    functional/a_t2a_stream_response.json records every chunk's arrival time and byte count.
# b) speech-to-speech with the checkpoint's own assets/user_audio.wav.
# c) image-to-text-and-speech with functional/c_shapes.png (red circle left, blue square right).
# d) one 123-word English utterance through the benchmark, see prompts/meta_long_utterance.lst.
# All three requests go to POST /v1/chat/completions with
#   "modalities": ["text","audio"],
#   "chat_template_kwargs": {"enable_thinking": false, "use_tts_template": true}
# and max_tokens 128 (a, b, c) or 2048 (d).

############ problem reproductions (step 6) ############
# P1: the default duplex profile, with no session-mode variable set
unset VLLM_OMNI_MINICPMO_5_5_SESSION_MODE
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_5_5.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800   # issue/p1_serve.log

# P2: the A2 graph settings squeezed onto the default two-card layout
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn
vllm-omni serve $MODEL --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/p2_default_graphs.yaml \
  --host 127.0.0.1 --port $PORT --stage-init-timeout 1800 --init-timeout 1800   # issue/p2_serve.log
# then the benchmark above with C=8 N=80 (issue/p2_bench_c8_n80.*), then:
curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health            # immediately, and again after 60 s

# P3: duplex thinker cancel-and-reply, selected by node id because the marker only lists A3
pytest -s -v 'tests/e2e/online_serving/test_minicpmo_5_5_duplex.py::test_duplex_thinker_cancel_and_reply_npu[tools-omni_server0]' \
  --run-level full_model      # three times -> issue/p3_tools_run1.log .. run3.log
pytest -s -v 'tests/e2e/online_serving/test_minicpmo_5_5_duplex.py::test_duplex_thinker_cancel_and_reply_npu[no_tools-omni_server0]' \
  --run-level full_model      # once -> issue/p3_no_tools_run1.log
