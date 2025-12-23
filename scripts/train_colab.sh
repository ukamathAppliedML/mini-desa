#!/bin/bash
# Train Mini-DESA on Colab (T4/L4 GPU)
# Uses 3B model without SFT

set -e

echo "============================================================"
echo "Mini-DESA Training - Colab (3B)"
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
python train.py --preset colab

echo ""
echo "Testing..."
python inference.py --model ./checkpoints/final --corpus data/corpus.jsonl \
    --question "When was Einstein born?"

python inference.py --model ./checkpoints/final --corpus data/corpus_unseen.jsonl \
    --question "Who founded Tesla?"
