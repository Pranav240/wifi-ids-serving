# Deviations and additions

Changes to `PLAN.md` after the tag `serving-plan-v1`, and runs that did not count.

**A1, addition (before any test score was read).** The new feature list contains `wlan.seq`, a packet counter, and the signal strength.
Almost every window is therefore unique, and "no exact copy" is easy to satisfy. `src/near_copies.py` counts test windows that equal a training window once
these two are ignored: 15,229 of 34,102 (44.7%). The plan's split and tests are unchanged. Accuracy is also reported without these near-copies.

**A2, finding.** With the paper's settings, LightGBM's training breaks down on the new data: its raw scores grow without limit after about
30 rounds and it stops at 159 of 300. The saved model is useless. It was not retrained with other settings, because the plan allows
no tuning. `src/lightgbm_failure.py` shows the breakdown round by round. It does not affect the A/B tests, which use the neural networks only.

**A3, finding after the A/B tests: INT8 answers depend on the processor.** The deployed INT8 CNN gave 2 of 100 made-up windows another class than the laptop. The
same container on an emulated processor without VNNI instructions gives exactly the same difference, the float32 model none. On 3,000 real test
windows the CNN's answers are identical, but the LSTM (16) and the Transformer (34) change some classes. `ops/check_cpu.py`, `results/int8_cpu.json`.

**A4, finding after the A/B tests: two INT8 models depend on the batch.** The LSTM and the Transformer are quantized dynamically, so each batch sets its own
number range. Sent one at a time they lose nothing, but in shuffled batches accuracy falls (`results/int8_cpu.json`). The A/B tests sent one window at a time and are not
affected. The INT8 accuracy of these two in `results/speed.json` was measured in batches of 256 in file order and is specific to that. No model was changed.
