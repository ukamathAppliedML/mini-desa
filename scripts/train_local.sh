#!/bin/bash
# Train Mini-DESA locally (CPU/MPS)
# Uses 0.5B model with SFT warmup

set -e

echo "============================================================"
echo "Mini-DESA Training - Local (0.5B)"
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
python train.py --preset local

echo ""
echo "Testing on training corpus..."
python inference.py --model ./checkpoints/final --corpus data/corpus.jsonl \
    --question "When was Einstein born?"

echo ""
echo "Testing on unseen corpus (generalization)..."
python inference.py --model ./checkpoints/final --corpus data/corpus_unseen.jsonl \
    --question "Who founded Tesla?"

echo ""
echo "Done! To use the model:"
echo "  source venv/bin/activate"
echo "  python inference.py --model ./checkpoints/final --corpus YOUR_CORPUS.jsonl --interactive"
