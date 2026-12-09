# UniAudio Generation Expert LoRA

1. Verify the LoRA target names and adapter count. Unit-test zero-update compatibility, frozen base weights, task-balanced accumulation, and the LR endpoints. Keep the published `Model_stage3.forward` and frozen inference pipeline.
2. Freeze a deterministic order of 2,048 unique AudioCaps train sounds. Verify source hashes and retain the first 10 seconds at most. Encode the first 64 through the existing frozen Codec into a separate cache. Bind the cache to the train manifest, model, clip policy and token hashes.
3. Run the 64-exposure Mix smoke on one V100. Require complete per-stage supervision, finite losses and gradients, full coverage, zero skipped updates, and exact replay from the saved final pre-update checkpoint. Record the accelerator peak and timings.
4. After the smoke passes, encode the remaining rows and train ReCA-only, T2A-only and Mix on the same ordered data, 512 planned optimizer windows each. Save adapter and resume state at matched exposure. Reuse cached samples across arms.
5. Compare to the frozen Base on the independent AudioCaps development manifest under the fixed generation protocol. Report both generation stages and pair the utterance metrics. Use the formal test only after configuration selection.
