#!/bin/bash
# The three planned A/B tests, one after the other. The service runs without metrics.
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/Scripts/python.exe; export PYTHONUTF8=1 SERVE_MODELS=CNN,LSTM,Transformer
for m in CNN LSTM Transformer; do $PY -m src.stream produce $m || exit 1; done
$PY -m uvicorn src.service:app --port 8000 --log-level warning --no-access-log > logs/service.log 2>&1 &
S=$!; trap "kill $S" EXIT; sleep 10
for m in CNN LSTM Transformer; do echo "$(date +%T) $m"; $PY -m src.stream route $m && $PY -m src.evaluate $m || exit 1; done
