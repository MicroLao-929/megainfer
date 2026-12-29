# GLM-5.4 accuracy replay on one Ascend 950DT node

This harness compares the original vLLM-Ascend service with HybridInfer direct inference. It does not benchmark latency. Use TP8, DP1, EP8, the same ModelSlim weights, FP8 KV, disabled prefix caching, text-only greedy decoding and seven MTP proposals. The reference uses FULL_DECODE_ONLY. The direct worker uses eager execution and manages the model forward, block tables, draft inputs and committed positions.

## Reproduction

1. Use the pinned vLLM `a2bf3a188` and vLLM-Ascend `6b4bb6da0` environment with the matching CANN, native operators, `bin/env.sh` and `bin/serve.py`. The deployment directory must contain the original integration environment. Keep the model checkpoint and raw requests outside Git. Initialize the HybridInfer submodule at the parent repository's pinned revision.
2. Freeze the existing 512 and 2048 input sets using `prepare.py WEIGHTS ARCHIVED_INPUTS DATA`. Each group has eight distinct requests. The text must encode back to the original token IDs, including template tokens. The benchmark forces 1,024 output tokens per request and ignores EOS.
3. Submit `bash run.sh ENV_DIR DATA OUTPUT_PARENT native` and `bash run.sh ENV_DIR DATA OUTPUT_PARENT direct` as separate tasks via the authorized Ascend pool. Use absolute paths for the script and directories. The two environments must use identical weights and topology. Do not promote incomplete, interrupted or nonzero-exit jobs. The scripts snapshot the harness and the direct worker in each run directory.
4. Run `python3 compare.py REFERENCE_DIR TRIAL_DIR` offline. It checks the reference command, all input digests, the eight rank outputs, the MTP cursor trace, and every generated ID. Failure is nonzero. An eight-rank run represents **one** 16,384-token comparison. A token match against the same topology is not an independent assessment of model quality or of TP4 equivalence.

## Full Target verification

Use [the full Target harness](full/README.md) to run the HybridInfer
`megakernel_target` backend with the same native reference. The formal run
checks the 106-call graph, session replays, weight bindings and token parity.
Use `compare.py` only for direct inference.

## Scope

Only C1 fixed-length greedy replay is supported by this entry point. It does not provide online scheduling, model-quality evaluation, or serving throughput numbers. Each rank initializes its own NPU and distributed groups via the plugin's private platform initialization path. No vLLM EngineCore, Scheduler or NPUModelRunner is constructed by the direct worker. The checkpoint's training recipe specifies a TP4 limit, so this is same-topology execution validation only.
