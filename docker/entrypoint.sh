#!/bin/sh
set -e
if [ ! -f models/spam_pipeline.joblib ]; then
  python -m ml.download
  python -m ml.train
fi
exec uvicorn backend.main:app --host 0.0.0.0 --port 8000
