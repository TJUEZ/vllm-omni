# MiniCPM-o 5.5 turn mode on four Ascend 910B3 NPUs: evidence

Test evidence for a proposed vLLM-Omni change that adds an A2 deployment and
A2 CI coverage for MiniCPM-o 5.5 `turn` mode. The runs are in progress. Result
files are added here when they finish.

- Base: vLLM-Omni `04e65ff07d60d47724294460e8a8561fd7cfe96f`
- Tested commit: `9b75bfb1f8cc0633dd5c724d58427f615f7e6ff2` (tree `c7cdd449d6098ce13e6c460b9b759011527bf140`)
- `patch/`: the tested change as a diff and as a git bundle on that base
- `tools/sanitize.py`: replaces host details such as addresses, user names and
  home paths in the logs

AI assistance: Claude Code runs the experiments and collects these files.
