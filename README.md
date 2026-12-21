# wifi-ids-serving

Does a smaller INT8 version of an intrusion detection model make its service faster without losing accuracy? This project
replays Wi-Fi packets from the AWID3 dataset as a stream, sends each window to one of two versions of the same model, and decides
with a test whose rules were fixed beforehand.

**Answer: no difference that matters.** INT8 files are less than half the size, but requests did not get faster. They were
1–2% slower, far below the 10% that the plan calls relevant. Accuracy held.

The rules are in [PLAN.md](PLAN.md), locked with the tag `serving-plan-v1` before any data was processed. Everything that came up later is in
[DEVIATIONS.md](DEVIATIONS.md). The dataset, models and features follow
[wifi-ids-aggregation-not-architecture](https://github.com/Pranav240/wifi-ids-aggregation-not-architecture).

## The weakest part

- **The accuracy is flattered by near-copies.** No test window is an exact copy of a training window, and a test proves it. But the features include a packet
  counter (`wlan.seq`), which makes almost every window unique. Ignoring the counter and the signal strength, 44.7% of test windows equal a training
  window. Without them the CNN scores 98.11% instead of 98.42%. The same devices are also on both sides of the split.
- **The CNN could not have won.** The model needs only 8% of the time of a request, the rest is HTTP, JSON and scaling. Even a model that takes no time at
  all would have stayed below the 10% the plan asks for. The same holds for the LSTM. This was visible before the test and should have been checked while planning.
- **LightGBM's training broke down** (18% accuracy). It was not repaired, because the plan allows no tuning.

## A/B test on replayed traffic

34,102 test windows, each sent once, one at a time, to a version picked at random. Three replays, no live users.

<!-- ab -->
| Model | p50 request, float32 → INT8 | Change (98.3% interval) | Accuracy, float32 → INT8 | Change in points (98.3% interval) | Outcome |
|---|---|---|---|---|---|
| **CNN** (primary) | 2.73 → 2.78 ms | +1.9% (+1.6% to +2.3%) | 98.32% → 98.29% | -0.03 (-0.41 to +0.32) | **no difference** |
| **LSTM** | 2.64 → 2.66 ms | +0.7% (+0.4% to +1.1%) | 98.12% → 98.35% | +0.23 (-0.12 to +0.57) | **no difference** |
| **Transformer** | 3.16 → 3.22 ms | +1.6% (+1.2% to +1.9%) | 98.38% → 98.47% | +0.09 (-0.21 to +0.39) | **no difference** |
<!-- /ab -->

*No difference* means: the whole interval for latency lies within ±10%, and an accuracy loss of 1 point or more is ruled out.
The intervals still show that INT8 was slightly slower. The plan expected no difference, but for the wrong reason: it assumed INT8 would shorten the
model's share of the time, and it did not.

<!-- ab_detail -->
| Model | Version | Windows | p50 ms | p95 ms | of which model, p50 ms | Macro-F1 | Windows needed | Failed |
|---|---|---|---|---|---|---|---|---|
| CNN | float32 | 17,036 | 2.73 | 3.86 | 0.228 | 0.982 | 4,460 | 0 |
| CNN | INT8 | 17,066 | 2.78 | 3.91 | 0.268 | 0.982 | 4,460 | 0 |
| LSTM | float32 | 17,036 | 2.64 | 3.67 | 0.209 | 0.980 | 4,980 | 0 |
| LSTM | INT8 | 17,066 | 2.66 | 3.69 | 0.220 | 0.983 | 4,980 | 0 |
| Transformer | float32 | 17,036 | 3.16 | 4.46 | 0.645 | 0.983 | 4,307 | 0 |
| Transformer | INT8 | 17,066 | 3.22 | 4.50 | 0.676 | 0.983 | 4,307 | 0 |
<!-- /ab_detail -->

## Speed of the model alone

One CPU thread, a fresh process per measurement, 5 repeats of 2,000 windows, mean ± standard deviation. p50 and p95 are for one window at a time,
windows per second for batches of 64. No network, no web server.

<!-- speed -->
| Model | Version | p50 ms | p95 ms | Windows per second | Peak memory MB |
|---|---|---|---|---|---|
| CNN | original library | 0.892 ± 0.042 | 1.385 ± 0.053 | 38,522 ± 1,008 | 371 ± 0 |
| CNN | ONNX float32 | 0.101 ± 0.001 | 0.173 ± 0.013 | 24,510 ± 1,687 | 152 ± 0 |
| CNN | ONNX INT8 | 0.130 ± 0.001 | 0.167 ± 0.031 | 25,590 ± 3,089 | 152 ± 0 |
| LSTM | original library | 1.165 ± 0.042 | 1.783 ± 0.119 | 21,805 ± 476 | 374 ± 0 |
| LSTM | ONNX float32 | 0.093 ± 0.000 | 0.121 ± 0.022 | 61,200 ± 1,445 | 152 ± 0 |
| LSTM | ONNX INT8 | 0.103 ± 0.001 | 0.133 ± 0.021 | 73,727 ± 5,893 | 152 ± 0 |
| Transformer | original library | 1.322 ± 0.019 | 2.162 ± 0.068 | 8,262 ± 153 | 383 ± 1 |
| Transformer | ONNX float32 | 0.462 ± 0.004 | 0.635 ± 0.034 | 8,953 ± 155 | 152 ± 0 |
| Transformer | ONNX INT8 | 0.489 ± 0.003 | 0.753 ± 0.095 | 10,188 ± 532 | 152 ± 0 |
| Random Forest | original library | 24.973 ± 0.278 | 31.917 ± 2.502 | 1,867 ± 59 | 748 ± 0 |
| Random Forest | ONNX float32 | 0.197 ± 0.006 | 0.307 ± 0.012 | 11,012 ± 173 | 1,981 ± 1 |
| XGBoost | original library | 2.351 ± 0.015 | 3.473 ± 0.105 | 4,822 ± 52 | 342 ± 1 |
| XGBoost | ONNX float32 | 0.499 ± 0.015 | 0.787 ± 0.104 | 4,383 ± 269 | 231 ± 0 |
| LightGBM | original library | 1.508 ± 0.020 | 2.402 ± 0.216 | 2,656 ± 30 | 218 ± 0 |
| LightGBM | ONNX float32 | 0.285 ± 0.006 | 0.392 ± 0.045 | 8,853 ± 92 | 178 ± 0 |
| Decision Tree | original library | 0.187 ± 0.002 | 0.295 ± 0.048 | 252,561 ± 21,945 | 158 ± 0 |
| Decision Tree | ONNX float32 | 0.028 ± 0.000 | 0.037 ± 0.007 | 1,037,400 ± 77,906 | 152 ± 0 |
<!-- /speed -->

- **ONNX Runtime was the real gain**, not INT8: 3 to 13 times faster than Keras and over 100 times faster than scikit-learn's Random Forest for one window. For batches this does not
  always hold: Keras is faster for the CNN.
- **INT8 is slower for single windows on all three networks.** It gives more windows per second in batches for the LSTM and the Transformer, but **at a price: their accuracy falls in batches** (next section).
- **ONNX needs more memory for the Random Forest,** about 2 GB at its peak.

## Accuracy

On all 34,102 test windows. *Noisy* adds the paper's test noise. One training run per model, so this table does not say which model is better.

<!-- quality -->
| Model | Version | Accuracy | Macro-F1 | Accuracy without near-copies | Noisy accuracy | Noisy macro-F1 |
|---|---|---|---|---|---|---|
| CNN | ONNX float32 | 98.42% | 0.983 | 98.11% | 91.15% | 0.906 |
| CNN | ONNX INT8 | 98.16% | 0.981 | 98.13% | 90.92% | 0.905 |
| LSTM | ONNX float32 | 98.23% | 0.981 | 97.84% | 91.85% | 0.909 |
| LSTM | ONNX INT8 | 98.09% | 0.980 | 97.76% | 91.83% | 0.907 |
| Transformer | ONNX float32 | 98.45% | 0.983 | 98.02% | 89.18% | 0.891 |
| Transformer | ONNX INT8 | 98.28% | 0.982 | 97.89% | 89.10% | 0.888 |
| Random Forest | ONNX float32 | 98.80% | 0.988 | 98.39% | 91.61% | 0.906 |
| XGBoost | ONNX float32 | 99.33% | 0.993 | 99.14% | 90.41% | 0.865 |
| LightGBM | ONNX float32 | 18.41% | 0.076 | 13.56% | 19.71% | 0.100 |
| Decision Tree | ONNX float32 | 97.02% | 0.964 | 95.38% | 59.41% | 0.560 |
<!-- /quality -->

### INT8 is fragile

Found after the A/B tests, on random test windows. The float32 models show none of this.

- **Batches:** the INT8 LSTM and Transformer set their number range from the whole batch. One at a time they reach 98.3% and 98.5%, in shuffled
  batches of 64 96.6% and 96.9%, in batches of 1,000 only 90.3% and 90.2%. The CNN has a fixed range and does not change. The INT8 values
  of the LSTM and the Transformer in the table above hold only for its batches (256 windows in file order).
- **Processors:** without the VNNI instructions that this laptop has, the same INT8 files can answer differently. The accuracy of the LSTM falls from 98.4% to 98.1%, that of
  the Transformer from 98.6% to 97.8% (3,000 windows, emulated processor). The CNN's answers stay the same.

## Data: 37 million packets with Dask

All 745 CSV files (43 GB) on a laptop with 4 cores, in 3 worker processes. Dask was chosen over PySpark because the work is one independent task per file plus one step per
capture, the same Python code can build windows in the batch and in the stream, and it needs no Java or Hadoop files on Windows.

<!-- batch -->
| Step | Out of it | Seconds | Peak MB so far, main process | Peak MB so far, largest of 3 workers |
|---|---|---|---|---|
| Read sender, order and label | 36,962,899 packets | 127 | 142 | 210 |
| Build windows, assign blocks to splits | 36,962,587 packets | 78 | 1,546 | 210 |
| Choose features (training rows only) | 35,328 packets | 93 | 1,844 | 826 |
| Read the chosen features | 36,962,587 packets | 415 | 1,844 | 826 |
| Write windows to Parquet | 3,693,849 windows | 253 | 1,867 | 826 |
| Remove duplicates, final split | 3,192,121 distinct windows | 63 | 3,534 | 826 |
| **Total** |  | **1,028** |  |  |
<!-- /batch -->

- 3,693,849 windows, of which 3,192,121 are distinct.
- **Batch equals stream:** 59,913 windows built one packet at a time from the raw text are identical to the batch windows.
- The 22 features were chosen again, from packets of training windows only.

<!-- classes -->
| Class | Distinct windows | Train | Validation | Test | Near-copies in test |
|---|---|---|---|---|---|
| (Re)Assoc | 504 | 310 | 70 | 124 | 59% |
| Botnet | 6,197 | 3,634 | 592 | 1,971 | 0% |
| Deauth | 3,585 | 2,382 | 323 | 880 | 58% |
| Disas | 7,710 | 4,398 | 919 | 2,393 | 70% |
| Evil_Twin | 11,050 | 7,000 | 670 | 3,205 | 2% |
| Kr00k | 20,289 | 7,000 | 1,500 | 5,000 | 65% |
| Krack | 4,939 | 2,953 | 419 | 1,567 | 19% |
| Malware | 13,398 | 7,000 | 1,276 | 3,737 | 0% |
| Normal | 2,705,049 | 7,000 | 1,500 | 5,000 | 24% |
| SSDP | 383,545 | 7,000 | 1,500 | 5,000 | 97% |
| SSH | 756 | 511 | 20 | 225 | 0% |
| Website_spoofing | 35,026 | 7,000 | 1,500 | 5,000 | 67% |
<!-- /classes -->

SQL_Injection had too few distinct windows (73) and was left out. No window had mostly Rogue_AP packets, so that class is missing too. 8 windows
occur both as Kr00k and as Disas.

## Deployment

The CNN service also ran privately on Google Cloud Run on 2026-12-21, as a demo without users: at most one instance, sign-in required, no cloud
permissions ([settings and cost](docs/deployment.md)). It has been removed, so nothing is running now. A check with 100 made-up windows per version, sent one at a time:

- Requests without a valid sign-in were refused.
- float32 gave the same class as the laptop for 100 of 100 windows, INT8 for 98 of 100. Cloud Run's processor behaved like one without VNNI.
- A request took 74 ms (p50, float32), of which the model 0.3 ms. The rest is mostly the way from the laptop to the data centre. This is no speed test.

## What this does not show

- **Not live and not production.** Recorded packets are replayed on one laptop that also runs the broker, the client and the service. The Cloud Run copy was a private demo without traffic and has been removed.
- **Not "at scale".** The client sends one request at a time, so nothing is said about many clients at once.
- **One dataset, one recording setup, few devices.** Good scores here do not mean that attacks on another network would be found.
- **Not real traffic proportions.** Common classes are capped, so accuracy would differ on real traffic, which is mostly Normal.
- **The A/B result holds for this laptop.** The tests were not repeated on other processors, and INT8 can pay off on other processors or with larger models.
- **No model is shown to be better than another.** There is one training run each.

## How it works

```
AWID3 CSV --Dask--> Parquet windows --> split without copies --> training --> ONNX / INT8
test windows --> producer --> Redpanda --> router --(random)--> FastAPI: champion | challenger --> SQLite --> test --> dashboard
```

| Part | Code |
|---|---|
| Batch and stream windows | `src/batch.py`, `src/windows.py`, `src/check_stream.py` |
| Leak checks | `src/leaks.py`, `tests/test_data.py` |
| Training, export, INT8 | `src/train.py`, `src/export.py` |
| Service | `src/service.py`, `Dockerfile` |
| Speed comparison | `src/bench.py` |
| Replay, router, A/B rule | `src/stream.py`, `src/evaluate.py`, `src/decide.py` |
| Monitoring | `ops/` (Prometheus and Grafana, local) |
| Dashboard and its tests | `src/dashboard.py`, `web/`, `e2e/` |

## Run it (Windows, PowerShell)

The dashboard with the recorded results needs no data:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn src.dashboard:app --port 8092
```

Tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
npm ci
npx playwright install chromium
npm run test:e2e
```

Everything again, with the AWID3 CSV files in `D:\awid3\CSV` (or set `AWID3_DIR`) and Docker running:

```powershell
.\.venv\Scripts\python.exe -m src.batch
.\.venv\Scripts\python.exe -m src.check_stream
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.near_copies
.\.venv\Scripts\python.exe -m src.export
.\.venv\Scripts\python.exe -m src.bench
docker compose -f ops/docker-compose.yml up -d --wait redpanda
bash ops/run_ab.sh
.\.venv\Scripts\python.exe -m src.readme_tables
```

`src.evaluate` refuses to overwrite a result, so the A/B test cannot be repeated by accident.

Grafana, with metrics switched on (they are off by default):

```powershell
$env:METRICS_ENABLED = "1"
.\.venv\Scripts\python.exe -m uvicorn src.service:app --port 8000
```

```powershell
docker compose -f ops/docker-compose.yml --profile monitoring up -d
```

Then open http://localhost:3001/d/model-service.
