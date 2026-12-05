# vLLM patches

Applied to the installed vLLM Python sources at build time (`patch -p1` in `site-packages`), after the wheel is installed. Drop a patch once the pinned `VLLM_REF` includes the fix: the build fails if a patch no longer applies.

| Patch | Fixes |
|---|---|
| `0001-rdna-hybrid-w4a16-symmetric-gptq.patch` | `RDNAHybridW4A16LinearKernel` reads the `qzeros` that symmetric GPTQ / AutoRound checkpoints still carry as asymmetric zero-points, and warmup fails with `zp row stride ... must match scales ...`. Retire the unused zero-points the way the Marlin and Conch kernels do. |
