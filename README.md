# MiniCPM-o 5.5 turn mode on four Ascend 910B3 NPUs: evidence

Raw results behind a proposed vLLM-Omni change. The change adds
`vllm_omni/deploy/minicpmo_5_5_a2.yaml`, a turn deployment for four 64 GiB
Ascend A2 (910B3) NPUs, runs the MiniCPM-o 5.5 NPU platform and turn tests on
A2 in CI, and adds a 910B3 recipe. It also holds the logs for an issue about the
A2 problems the change does not fix.

## Revisions

- Base: vLLM-Omni `04e65ff07d60d47724294460e8a8561fd7cfe96f`.
- Tested commit: `9b75bfb1f8cc0633dd5c724d58427f615f7e6ff2`, tree
  `c7cdd449d6098ce13e6c460b9b759011527bf140`. The pull request head differs
  from this tree in five files. The recipe, one line of
  `docs/serving/realtime_duplex_api.md` and a paragraph of
  `docs/design/fullduplex.md` were written from these runs, and no run reads
  them. The other two are one key in
  `.buildkite/common/ci_source_file_dependencies.yml` and one line of
  `tests/buildkite/test_upload_pipeline.py`: the run in
  `logs/test_d_upload_pipeline.log` used them as they were before the change,
  and only the test was re-run afterwards, on another machine.
- `patch/`: the tested commit as a diff and as a git bundle on the base, with
  `SHA256SUMS`.
- Hardware: physical cards 0-3 of one Atlas 800T A2 host, 4 of its 8 910B3
  64 GiB NPUs. Image, toolkit and package versions are in `v3/env.txt` and
  `v3/supplement/collect_env.txt`.

## Layouts

| Name in file names | Deploy file | Cards |
| --- | --- | --- |
| `a2` | `minicpmo_5_5_a2.yaml` from the change (copy in `v3/config/`) | 0-3 |
| `a2_1rep` | the same with one Code2Wav replica on card 3 (`v3/config/a2_1rep.yaml`) | 0-3 |
| `default` | `minicpmo_5_5.yaml` from the base, `turn` profile | 0, 1 |
| `p2_default_graphs` | the A2 graph settings on the default two-card layout, for issue item 1 (`v3/config/p2_default_graphs.yaml`) | 0, 1; 0 and 3 in `supplement2/` |

The servers behind `bench/`, `quality/` and `functional/` ran with
`VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn`. The tests start their own servers.

## Files

`v3/` was run on 2026-12-31. `v3/commands.sh` has the exact container,
install, server, benchmark and test commands.

- `bench/`: the throughput sweep, `<layout>_c<concurrency>_r<run>.json` and
  `.txt` from `vllm bench serve --omni`, plus `long_a2_c*` for the long
  utterance and `p2_c8_n80` for issue item 1.
- `quality/<layout>/`: 40-prompt Seed-TTS WER runs at concurrency 8, with the
  generated audio.
- `functional/`: single requests with their request, response and audio. See
  `functional/NOTES.txt`, and the note on item d below.
- `hbm/`: HBM samples every 2 s. Each line is a Unix time followed by the MiB
  used on cards 0, 1, 2 and 3. The sampler kept running after each layout's
  server had stopped, so all three files end at the same time; to get one
  layout's peak, window its file to that server's lifetime, which the matching
  file in `logs/` dates. Most of these files carry numbers with a stray `/`
  appended, left by the sampler's text split; the number before it is the
  value. `idle_baseline.txt` uses the `<used> / 65536` form instead.
- `logs/`: server logs and the CI test logs.
- `issue/`: logs for the three issue items.
- `prompts/`: `meta.lst` (160 English sentences) and
  `meta_long_utterance.lst` (one 123-word passage).
- `config/`: the deploy files listed above.

`v3/supplement/` was run later the same day on the same commit, image,
weights, reference voice and prompts. `supplement/commands.sh` has its
commands and `supplement/NOTES.txt` its findings.

- `bench/` and `quality/long_a2_*`: the long utterance again, without and with
  the WER evaluation, with the audio saved.
- `quality/{a2,default}_n160/`: WER on all 160 prompts for both layouts.
- `quality/{a2,default}_n40_retest/`: a repeat of the 40-prompt v3 runs.
- `asr.txt` and `functional/`: Whisper transcripts of the v3 functional audio,
  and a reproduction of item d with its returned text.
- `collect_env.txt`: the output of the tested checkout's `collect_env.py` in
  the container.

`v3/supplement2/` asks whether the A2 file's graph settings cause the garbling
heard in long speech. It does not: the same two-card placement with everything
eager garbles too. It ran on the same commit, image and weights, but on
physical cards 0 and 3 only, because another user's job held cards 1 and 2, so
its latency numbers are not comparable with `v3/`. `supplement2/NOTES.txt` has
the findings and `supplement2/commands.sh` the commands.

- `r1_*` and `r4_*`: two long replies, each on both deployments, with request,
  response, returned text and audio. R1 asks nothing of the model and gets a
  reply with a markdown list; R4 asks for plain sentences.
- `quality/r2_{default,graphs}/`: a 245-word passage read through the
  benchmark, 3 requests at concurrency 1, with the audio.
- `asr_long_items.json`: Whisper transcripts of four of the long clips.
- `config/p2_default_graphs.yaml`, `logs/`, `hbm/`: the deployment used for
  the graph side, its server logs and HBM samples for cards 0-3.

## Known limits

- The prompts are not the official Seed-TTS test set, so the numbers compare
  only with runs on these prompts. See `v3/env.txt`.
- `v3/functional/d_long_utterance` is not long-utterance text to speech. The
  request asked nothing of the model, so it replied with a 70 s commentary on
  the passage. The long-utterance evidence is `v3/bench/long_a2_*` and
  `v3/supplement/quality/long_a2_*`. See `supplement/NOTES.txt` sections 3
  and 4.
- WER counts "7 o'clock" for "seven o'clock" as an error. That accounts for
  half of the errors in the 160-prompt runs.
- Speech longer than about 40 s degrades, on the A2 file and on the unchanged
  default file alike, and no output ran past 70.16 s of audio. See
  `v3/supplement2/NOTES.txt`. The qualified results are the short prompts and
  the 123-word passage.
- The reference voice and the speech-to-speech input are not published. Both
  are files from the checkpoint, and `v3/env.txt` gives their SHA-256.

## Redaction

`tools/sanitize.py` replaced the host's LAN address with `<ip>` in the logs.
`REDACTIONS.txt` in each directory counts the replacements. Paths such as
`/work`, `/tmp` and `/root/.cache` are inside the container. For Opus audio
the script checks only the metadata tags, because short strings match random
bytes in compressed audio. `supplement/NOTES.txt` section 8 has the details.

AI assistance: Claude Code ran the experiments through an agent on the
contributor's host, collected these files and wrote this README.
