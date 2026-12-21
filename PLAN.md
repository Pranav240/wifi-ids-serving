# Plan: streaming, A/B-tested model service

Written and tagged (`serving-plan-v1`) before the data was processed and before any model was trained or
scored. After the tag, this file, `src/config.py` and `src/decide.py` do not change. If something has to
differ, it goes in `DEVIATIONS.md` with the reason, and the original rule stays here.

**Question.** If a smaller INT8 version of an intrusion detection model replaces the normal version behind the
same service, does a client get faster answers without losing accuracy?

**Already done before this plan:** the exports were tried on models with random weights and random numbers, only
to see that the tools work. No real window was scored.

## 1. Data

- **Source:** all 745 AWID3 CSV files, about 37 million packets (43 GB). An earlier 11.1M-row file is a random 30% sample of
  packets and cannot give windows of consecutive packets, so it is not used.
- **Window:** 10 packets in a row from the same sender (`wlan.sa`, else `wlan.ta`, else `wlan.bssid`) within one capture, in
  frame order, no overlap. Label: the most common packet label; ties go to the first name in alphabetical order.
- **Split, before anything else is looked at:** 20 neighbouring windows of one sender form a block. A hash of
  capture, sender and block number (seed 42) puts each block in train (60%), validation (10%) or test (30%).
- **Features:** chosen again with the paper's rules (its stage 01 code, unchanged), from packets of training windows only: up to
  1,500 attack and 1,500 Normal packets per capture, from up to 4 files each.
- **Duplicates:** two windows are duplicates if all 10 × F values are equal as float32, with blanks equal to blanks.
  Each distinct window is kept once. If it occurs in several splits, it stays in the first of train, validation,
  test. If it occurs with several labels, it gets the most common one, and the number of such windows is reported.
- **Second duplicate check:** blanks are filled with the training median, which can make two windows equal. Any validation or test
  window whose filled and scaled values equal a training window's is removed and counted.
- **Classes:** a class needs 200 distinct windows, 30 of them in test. Others are left out and named. Caps per class: 7,000 train,
  1,500 validation, 5,000 test (random, seed 42).
- **Leak checks that must pass before any score is read:** no test or validation window equals a training window; no block is
  in two splits; the fill values, scaling and features do not change when all non-training rows are replaced by junk;
  early stopping uses validation only.

## 2. Models

All seven models of the paper, with its settings and training noise, no tuning, one seed (42): CNN, LSTM, Transformer
(its saved parameters), Random Forest, XGBoost, LightGBM, Decision Tree.

| Models | Champion | Challenger |
|---|---|---|
| CNN (**primary**), LSTM, Transformer | exported to ONNX, float32 | the same file quantized to INT8 |
| The four tree models | – | – |

- Random Forest had the highest accuracy without copies (96.28%, CNN 95.94%, no reliable difference), but ONNX Runtime's INT8 tools
  work on neural network layers, not on trees. So the CNN is the primary model. Trees are exported to ONNX and only take
  part in the speed comparison, original library against ONNX.
- INT8 method, fixed now: CNN static, calibrated on 500 training windows. LSTM and Transformer dynamic. No second attempt
  with other settings after seeing results.
- An export counts as correct if its probabilities differ from the original by less than 0.001 on the test set.

## 3. Speed comparison (offline)

- Every version runs in its own fresh process on this laptop, one CPU thread, same windows. 200 warm-up calls that are not counted.
- 5 repeats of 2,000 single windows, versions in a new random order in each repeat. Per repeat: p50 and p95 latency of one
  window, windows per second in batches of 64. Reported as mean ± standard deviation of the 5 repeats.
- Memory: peak memory of the process that loads only that version.
- Accuracy and macro-F1 on the whole test set, clean and with the paper's test noise (seed 123).

## 4. A/B test

**This is a test on replayed traffic from a dataset. There are no live users.**

- **Replay:** each test window once, in random order (seed 42), through a Kafka-compatible broker (Redpanda) on this laptop. One at a time:
  the next request is sent when the last one is answered.
- **Traffic split:** each window goes to champion or challenger with probability 1/2 (seed 42, decided before the run). Both versions run in the
  same FastAPI process. 500 warm-up requests with training windows are not counted.
- **Primary metric:** request latency as the router sees it (send to answer, including HTTP). Compared as challenger p50 / champion p50.
- **Guard metric:** accuracy difference, challenger minus champion.
- **Smallest differences that matter:** 10% latency, 1.0 point of accuracy.
- **Test:** bootstrap confidence intervals, 5,000 resamples, seed 42. Latency resamples runs of 100 consecutive requests, accuracy
  resamples whole blocks of neighbouring windows, because neither is independent. Three tests are run (CNN, LSTM, Transformer), so each
  interval is 98.33% (0.05 / 3).
- **Sample size:** all test windows. To show a loss below 1 point with 90% power at 97% accuracy takes about 7,900 windows per version, at
  95% about 12,800. If there are fewer, the test is reported as underpowered.
- **Stopping rule:** fixed size, no looking at results on the way. Each test runs once. A run is thrown away and repeated with the same seeds only if the
  broker, the service or the laptop fails, or if more than 0.1% of requests fail. Every such run is listed in `DEVIATIONS.md`.

**Outcome** (the code is `src/decide.py`). *Faster*: the whole latency interval is below 0.90. *Slower*: all of it above 1.10. *Same speed*: all of
it between. *Worse*: the accuracy interval reaches −1.0 point or lower, or lies fully below 0.

| | Accuracy holds | Accuracy worse |
|---|---|---|
| Faster | **win** | **trade-off**, not a win |
| Same speed | **no difference** | **loss** |
| Slower | **loss** | **loss** |
| None of these (interval too wide or across a limit) | **inconclusive** | **inconclusive** |

The CNN test answers the question. LSTM and Transformer are secondary.

## 5. Limits

One laptop (4 cores, 16 GB) that also runs the broker and the client. One dataset. Replay, not live. One model seed, so nothing is said about which
architecture is better. The same devices can appear in train and test: AWID3 has very few. Chosen features may include
ports and sequence numbers that identify a recording more than an attack. Capped classes do not have real traffic proportions.

## 6. Expectation, written before running

- **CNN A/B test: no difference.** The CNN is tiny, so it needs well under 0.2 ms, while an HTTP request needs a few milliseconds. INT8 can
  only shorten the small part. The accuracy change should stay below 0.5 points.
- **LSTM: no difference. Transformer:** the largest gain of the three offline, but still less than 10% of a request.
- **Trees:** ONNX is several times faster than scikit-learn for one window, with equal answers.
- **Files:** INT8 files are about a third of the size. Process memory hardly changes, because the runtime itself uses most of it.
