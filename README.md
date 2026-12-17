<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img src="docs/assets/hero-light.svg" alt="Attention and Vision Transformers: attention in NumPy, Transformer parameters, ResNet50 vs ViT-B/16" width="100%">
</picture>

<br><br>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-attention_from_scratch-013243?logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-torchvision-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-recommended_for_Part_3-76B900?logo=nvidia&logoColor=white)
![Seed](https://img.shields.io/badge/seed-42-6366F1)

**[Results](#results-at-a-glance)** · **[Part 1](#part-1--scaled-dot-product-attention-numpy)** · **[Part 2](#part-2--transformer-encoder-parameter-analysis)** · **[Part 3](#part-3--resnet50-vs-vit-b16-on-oxford-iiit-pet)** · **[Run it](#requirements)**

</div>

<br>

# Attention Mechanisms and Transformer Networks

Coursework for **ML2 / ΕΠ34 — Machine Learning and Applications** (Harokopio
University of Athens), Assignment 2: *Attention Mechanisms and Transformer
Networks*.

The project is organised in three self-contained parts:

1. **Part 1** — A from-scratch implementation of scaled dot-product attention in
   NumPy, applied to a self-attention and a cross-attention example, and verified
   against PyTorch.
2. **Part 2** — Parameter analysis of a small encoder-only Transformer
   (BERT-style) implemented in PyTorch.
3. **Part 3** — A transfer-learning comparison of a convolutional model
   (ResNet50) and a Vision Transformer (ViT-B/16) on the Oxford-IIIT Pet dataset.

## Results at a glance

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>Attention, by hand</h3>
      NumPy attention matches PyTorch's <code>scaled_dot_product_attention</code> within 1e-5, and the Greek words attend to their English translations.
    </td>
    <td width="33%" valign="top">
      <h3>133,642 parameters</h3>
      Every weight of a small BERT-style encoder accounted for. The word table alone is 47.9% of them.
    </td>
    <td width="33%" valign="top">
      <h3>94.06% on 37 breeds</h3>
      ViT-B/16 wins every setup. Even frozen, it beats the best fine-tuned ResNet50 (93.08% vs 92.18%).
    </td>
  </tr>
</table>

## Repository structure

```
.
├── experiment1.py            # Part 1 — scaled dot-product attention (NumPy)
├── experiment2.py            # Part 2 — Transformer encoder parameter analysis
├── experiment3.py            # Part 3 — ResNet50 vs ViT-B/16 transfer learning
├── E.npy                     # Token embedding matrix (Part 1)
├── W_Q_self.npy ...          # Projection matrices for the self/cross examples
├── vocab.json                # Vocabulary mapping for the embedding matrix
├── results/                  # Saved outputs: heatmaps (Part 1) and experiment3_outputs/ (Part 3)
└── docs/assets/              # README diagrams and charts
```

## Requirements

- Python 3.10 or newer
- NumPy
- Matplotlib
- PyTorch and TorchVision (Part 2 and Part 3; also used to cross-check Part 1)

A GPU is strongly recommended for Part 3, especially for full fine-tuning.

### Installation

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install numpy matplotlib torch torchvision
```

Install the PyTorch build that matches your CUDA version by following the
official instructions at https://pytorch.org if you intend to use a GPU.

---

## Part 1 — Scaled dot-product attention (NumPy)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/attention-flow-dark.svg">
  <img src="docs/assets/attention-flow-light.svg" alt="Cross-attention step by step: X greek 5x8 and X english 3x8 are projected to Q 5x4, K 3x4 and V 3x6, scores Q K transpose over root 4, softmax to A 5x3, A times V gives Y 5x6, checked against PyTorch" width="100%">
</picture>

<sub>The diagram plays the cross-attention example step by step. Every matrix is drawn at its real shape.</sub>

Implements `scaled_dot_product_attention(Q, K, V)` using NumPy only, runs it on
a self-attention example (English sentence) and a cross-attention example
(Greek queries attending to English keys/values), prints the shape of every
intermediate quantity, verifies the result against
`torch.nn.functional.scaled_dot_product_attention`, and renders the attention
matrices as heatmaps.

```
A = softmax_row( Q Kᵀ / √d_k )        Y = A V
```

The sentences are *"Maria isn't here"* and *"Δεν είναι εδώ η Μαρία"*. The embeddings have `d_model = 8`, queries and keys `d_k = 4`, and values `d_v = 6`.

```bash
python experiment1.py
```

Outputs:

- Console report of the matrix dimensions, intermediate shapes, and the
  NumPy-vs-PyTorch comparison (agreement within a 1e-5 tolerance).
- `attention_self.png` and `attention_cross.png` — attention heatmaps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/attention-maps-dark.svg">
  <img src="docs/assets/attention-maps-light.svg" alt="Attention heatmaps. Self-attention: each English word attends mostly to itself (0.61, 0.76, 0.59). Cross-attention: Δεν and είναι attend to isn't, εδώ to here, Μαρία to Maria, η is spread out" width="100%">
</picture>

<details>
<summary><b>The original heatmaps from the script</b></summary>

<br>

<p>
  <img src="results/attention_self.png" alt="Self-attention heatmap" width="49%">
  <img src="results/attention_cross.png" alt="Cross-attention heatmap" width="49%">
</p>

</details>

The required data files (`E.npy`, the `W_{Q,K,V}_{self,cross}.npy` projection
matrices, and `vocab.json`) are included in the repository.

---

## Part 2 — Transformer encoder parameter analysis

Instantiates a small encoder-only Transformer and prints, for every named
parameter, its shape and number of elements, together with the total parameter
count of the network. The script does not train the model; it is used to
analyse where the parameters come from.

```bash
python experiment2.py
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/params-dark.svg">
  <img src="docs/assets/params-light.svg" alt="Parameters: token embedding 64,000, position embedding 2,048, self-attention 33,280, feed-forward 33,152, LayerNorm 512, classifier head 650, total 133,642" width="100%">
</picture>

The model: token and position embeddings, two `nn.TransformerEncoderLayer` blocks (4 heads, post-norm), and a linear head on the first token. With a vocabulary of only 1,000 words, the embedding table is still the largest single block. Each self-attention layer and each feed-forward layer holds about the same number of weights.

---

## Part 3 — ResNet50 vs ViT-B/16 on Oxford-IIIT Pet

Loads both models pretrained on ImageNet-1K, replaces their classification heads
with a 37-class head, and compares two transfer-learning strategies:

- **Linear probing** — freeze the backbone, train only the head
  (Adam, learning rate 1e-3, 10 epochs, batch size 32, cross-entropy).
- **Full fine-tuning** — unfreeze the whole network and train with
  differentiated learning rates (small for the backbone, larger for the head).

On top of these, fine-tuning is repeated with **stronger augmentation** (RandAugment, colour jitter, random erasing), and then with **augmentation plus a learning-rate schedule** (2 warmup epochs, then cosine decay, 30 epochs).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/strategies-dark.svg">
  <img src="docs/assets/strategies-light.svg" alt="Four strategies: linear probing, full fine-tuning, plus strong augmentation, plus warmup and cosine schedule" width="100%">
</picture>

The dataset is downloaded automatically through TorchVision on the first run.

```bash
python experiment3.py
```

### Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
  <img src="docs/assets/results-light.svg" alt="Test accuracy. Linear probing: ResNet50 90.27%, ViT-B/16 93.08%. Full fine-tuning: 91.61%, 93.19%. Plus strong augmentation: 90.16%, 93.43%. Plus warmup and cosine: 92.18%, 94.06%" width="100%">
</picture>

<details>
<summary><b>Show the numbers as a table</b></summary>

<br>

From [`results/experiment3_outputs/comparison_table.txt`](results/experiment3_outputs/comparison_table.txt):

| Model | Strategy | Trainable params | Test acc | Time/epoch (s) |
| --- | --- | ---: | ---: | ---: |
| ResNet50 | linear probing | 75,813 | 0.9027 | 4.8 |
| ResNet50 | full fine-tuning | 23,583,845 | 0.9161 | 5.3 |
| ViT-B/16 | linear probing | 28,453 | 0.9308 | 11.6 |
| ViT-B/16 | full fine-tuning | 85,827,109 | 0.9319 | 23.0 |
| ResNet50 | fine-tuning + aug | 23,583,845 | 0.9016 | 7.7 |
| ViT-B/16 | fine-tuning + aug | 85,827,109 | 0.9343 | 23.2 |
| ResNet50 | fine-tuning + aug + sched | 23,583,845 | 0.9218 | 7.6 |
| ViT-B/16 | fine-tuning + aug + sched | 85,827,109 | **0.9406** | 23.2 |

The full per-epoch log is in [`training_logs.txt`](results/experiment3_outputs/training_logs.txt).

</details>

**What the numbers say.**

- **ViT-B/16 wins all four setups.** Its ImageNet features are strong enough that training only the 37-class head (28,453 weights) beats every ResNet50 run.
- **ResNet50 is cheaper.** It is 2 to 4 times faster per epoch.
- **Augmentation needs time.** Strong augmentation alone lowered ResNet50 by 1.5 points in 10 epochs. With 30 epochs and a schedule, both models reached their best results.

<details>
<summary><b>Training curves and test predictions of the best run (ViT-B/16, fine-tuning + aug + sched)</b></summary>

<br>

<img src="results/experiment3_outputs/curves_ViTB16_finetuning_plus_aug_plus_sched.png" alt="ViT-B/16 loss and accuracy curves over 30 epochs" width="100%">

<img src="results/experiment3_outputs/predictions_ViTB16_finetuning_plus_aug_plus_sched.png" alt="Test predictions of ViT-B/16: four correct and four wrong, such as American Pit Bull Terrier predicted as American Bulldog" width="100%">

</details>

<details>
<summary><b>Training curves of every run</b></summary>

<br>

| | ResNet50 | ViT-B/16 |
| --- | --- | --- |
| Linear probing | <img src="results/experiment3_outputs/curves_ResNet50_linear_probing.png" width="100%"> | <img src="results/experiment3_outputs/curves_ViTB16_linear_probing.png" width="100%"> |
| Full fine-tuning | <img src="results/experiment3_outputs/curves_ResNet50_full_finetuning.png" width="100%"> | <img src="results/experiment3_outputs/curves_ViTB16_full_finetuning.png" width="100%"> |
| + aug | <img src="results/experiment3_outputs/curves_ResNet50_finetuning_plus_aug.png" width="100%"> | <img src="results/experiment3_outputs/curves_ViTB16_finetuning_plus_aug.png" width="100%"> |
| + aug + sched | <img src="results/experiment3_outputs/curves_ResNet50_finetuning_plus_aug_plus_sched.png" width="100%"> | <img src="results/experiment3_outputs/curves_ViTB16_finetuning_plus_aug_plus_sched.png" width="100%"> |

</details>

### Command-line options

| Option           | Default | Description                                      |
|------------------|---------|--------------------------------------------------|
| `--epochs`       | `10`    | Number of training epochs.                       |
| `--batch-size`   | `32`    | Mini-batch size.                                 |
| `--lr-head`      | `1e-3`  | Learning rate for the classification head.       |
| `--lr-backbone`  | `1e-5`  | Backbone learning rate for full fine-tuning.     |
| `--subset`       | `None`  | Use only N samples per split (quick smoke test). |

Quick smoke test on a small subset:

```bash
python experiment3.py --epochs 1 --subset 300
```

Outputs (written to `experiment3_outputs/`):

- Per-epoch loss and accuracy curves for each run (`curves_*.png`).
- Correct and incorrect test-prediction galleries (`predictions_*.png`).
- A comparison table over all experiments (`comparison_table.txt`).

The outputs of the reported run are kept in [`results/experiment3_outputs/`](results/experiment3_outputs/).

> [!NOTE]
> The saved results cover 8 runs. The current `experiment3.py` defines 10: the `+ sched` runs are now called `+ cosine`, and two more runs with a step-decay schedule (`+ step`) were added after these results were saved.

## Notes

- Part 1 runs on CPU and completes in seconds.
- Part 3 downloads roughly 800 MB of image data on the first run and benefits
  significantly from a GPU.
- All experiments use a fixed random seed (42) for reproducibility.

## Authors

- Konstantinos Kotsaras

## License and rights

Copyright (c) 2026 Konstantinos Kotsaras. All rights reserved.

This repository was developed as academic coursework for ML2 / ΕΠ34 (Machine
Learning and Applications) at Harokopio University of Athens. The source code is
provided for educational and evaluation purposes. It may not be reproduced,
redistributed, or submitted as original work by others without the explicit
permission of the author.

The Oxford-IIIT Pet dataset and the pretrained ResNet50 and ViT-B/16 weights are
the property of their respective authors and are subject to their own licenses.

<div align="center">
<br>
<sub>Built by <a href="https://kotsaras.dev">Konstantinos Kotsaras</a></sub>
</div>
