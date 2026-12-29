# GLM-5.4 Target verification experiments

The `glm54` / `megakernel_target` backend verifies eight positions per MTP7
round in a single static BlockRT Session per rank. The 106-call endpoint
covers embedding through final normalization. Shorter endpoints and individual
operator probes are for diagnosis only.

## Formal C1 run

Use 16 prompts (8 at 512 input tokens, 8 at 2,048), each with 1,024 generated
tokens, TP8/EP8 and MTP7. Generate a fresh reference via ../run.sh in native
mode, then use its completed run directory as DATA. Keep the archived 128-token
results for historical reproduction only. The input filenames still describe
the original prompt archive.

    bash target.sh ENV DATA OUT SHMEM target106out1k MK_OUTPUT PROLOG EXPERT GATE 106 16 INDEX_K

The optional output length before INDEX_K defaults to 1,024. An explicit
shorter length is for separate diagnostic runs with fewer requests.
The full audit requires 16,384 matching IDs on every rank. Worker TPOT divides
decode time by 1,023 after the initial token. Use the pool for all NPU work.

## Execution

All hardware work, including AscendC compilation, runs in a pool lease on an A5 node.
The first four script arguments are the deployed GLM environment directory, the locked
input run root, a private output root and the SHMEM installation. The fifth selects
the experiment. Every attempt writes to a fresh directory. Check the pool exit code,
completion marker and numerical output together. A failed or conflicted attempt does
not qualify. Do not change the node's SDK or original model files.

- `capture_host.sh ENV MK_EXPORT OUT`, `symm.sh` and `abi.sh` bootstrap CPU-side support.
- `launch.sh ENV INPUTS OUT SHMEM inventory` runs the 16-request direct control with a
  first-forward inventory. Run `census.py RUN` afterwards. Distinguish actual launch
  observations from graph nodes and from controller-layer hook observations.
- `build.sh ENV INPUTS OUT SHMEM model` builds the Target operators and runs
  the BlockRT smoke test. The `build` variant prepares the entry operators. The `stats` and
  `merge` variants cover the attention branches. They export the current MK commit.
- `device.sh ENV INPUTS OUT SHMEM TEST [ABSOLUTE_OUTPUT] [AI_CORE_DIR] [ARGS...]`
  runs a device check in an isolated SDK installation root. `mixed` records whether
  automatic static reselection actually worked. `static_add_probe` explicitly loads
  the audited Add child and requires a downstream registered Add.
- `bank` uses FP8 synthetic paged KV, independent native QSFA references, rotated
  page tables and negative padding. Use `--merge` with the three-node build to check
  the final result. Empty rows use the native positive-mass predicate.
- `launch.sh ENV INPUTS OUT SHMEM gmm --count 1 --tokens 8` records the first W4A4
  call in prefill and T8 verification. `audit_gmm.py RUN` verifies the physical
  bindings and the observed nested TensorList fields on every rank.
- `compile_gmm` takes the completed GMM run as an argument. `w2_probe` and
  `expert_probe` take the completed compiler run. The latter uses synthetic
  single-allocation weights, changing group boundaries, activations and scales.
- `launch.sh ENV INPUTS OUT SHMEM expert COMPILE_RUN --count 1 --tokens 32`
  compares real local expert outputs to the live reference. `audit_expert.py RUN`
  checks valid row counts, addresses and the first three observed rounds. It does
  not test the router or the collectives.

## Limits

The code only borrows post-load tensors. Inspect each tensor's physical format, stride,
offset and data pointer, nested argument payload and lifetime. Do not add a clone,
format cast, dequantized weight buffer, temporary GM repack or store into spare scratch.
Guard bytes after a replay are an additional regression check. They cannot detect a
write that was restored during execution. The device implementation and every path
that can write to GM must be audited before qualifying a weight-consuming child.

A full verification graph must own all 106 logical calls, all required in-graph TP/EP
communication and KV writes, and final normalized hidden states. Prefill, draft, LM
head, sampling and logical commit stay external. Only compare throughput after
the full graph and token-level contract have been verified.
