#!/bin/bash
# Train Mini-DESA on cloud GPU (A100/H100)
# Uses 7B model (paper-faithful)

set -e

echo "============================================================"
echo "Mini-DESA Training - Cloud (7B)"
echo "============================================================"

# Check for venv
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate venv
source venv/bin/activate

# Install dependencies if needed
pip install -q -r requirements.txt

# Train
python train.py --preset cloud

echo ""
echo "Testing..."
python inference.py --model ./checkpoints/final --corpus data/corpus.jsonl \
    --question "When was Einstein born?"

python inference.py --model ./checkpoints/final --corpus data/corpus_unseen.jsonl \
    --question "Who founded Tesla?"
