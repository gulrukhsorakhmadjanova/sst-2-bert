# BERT SST-2 Fine-Tuning Project

This repository contains a full working implementation for fine-tuning BERT (bert-base-uncased) on the SST-2 sentiment classification task.

It includes:
- Training script using HuggingFace Trainer API
- Optional custom training loop
- Evaluation script with metrics + confusion matrix
- Model saving + logging

Run training:
```
python -m src.train --output_dir sst2_outputs --epochs 3
```

Run evaluation:
```
python -m src.evaluate --output_dir sst2_outputs --weights <path-to-best-checkpoint>
```
