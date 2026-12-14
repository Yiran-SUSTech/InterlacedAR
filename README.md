# Interlaced Autoregressive Image Generation

<div align="center">

[![TMLR](https://img.shields.io/badge/TMLR-2026-A42C25.svg)](https://jmlr.org/tmlr/)&nbsp;
[![Paper](https://img.shields.io/badge/Paper-TMLR-b31b1b.svg)](<PAPER_LINK>)&nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-<ARXIV_ID>-b31b1b.svg)](https://arxiv.org/abs/<ARXIV_ID>)&nbsp;
[![Project page](https://img.shields.io/badge/Project_page-More_visualizations-green)](<PROJECT_PAGE_LINK>)&nbsp;
[![Code](https://img.shields.io/badge/GitHub-InterlacedAR-blue)](https://github.com/Yiran-SUSTech/InterlacedAR)&nbsp;
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<p align="center">
<img src="assets/teaser.jpg" width=95%>
<p>

**Accepted at Transactions on Machine Learning Research (TMLR).**

This is the official PyTorch implementation of

> [**Interlaced Autoregressive Image Generation**](<PAPER_LINK>)
> <br>[Author One], [Author Two], [Author Three], [Author Four], [Author Five]
> <br>[Institution One], [Institution Two]

<!-- TODO: replace <PAPER_LINK>, <ARXIV_ID>, <PROJECT_PAGE_LINK> and the author placeholders. -->

## Introduction

Autoregressive (AR) image models generate tokens in raster order, one token per forward pass, so a 16×16 token grid needs 256 sequential steps. InterlacedAR replaces this chain with a 2D spatial hierarchy inspired by interlacing in classical graphics (Adam7 in PNG). The token grid is split into interleaved levels that are decoded from coarse to fine.

- **Canvas stage.** A small set of tokens on a sparse grid is decoded one by one and sets up the global structure of the image.
- **Progressive refinement stage.** The canvas is upsampled by nearest-neighbor interpolation to initialize the query embeddings of the unknown positions, and all queries of one level are predicted in a single forward pass.
- **Training.** Plain cross-entropy on a level-wise factorization that assumes within-level conditional independence. The model keeps a standard tokenizer and a decoder-only Transformer. The only changes are the interlaced attention mask and a level embedding injected through AdaLN.

On ImageNet 256×256, InterlacedAR-XL reaches an FID of 3.26 in 10 decoding steps, more than 16× faster than size-matched raster-scan AR models on the same hardware.

| Model | #Params | Resolution | Steps | FID-50K | Time (s, batch of 8, A100) |
|:---|:---:|:---:|:---:|:---:|:---:|
| InterlacedAR-B | 153M | 256 | 10 | 5.39 | 0.18 |
| InterlacedAR-L | 494M | 256 | 10 | 3.64 | 0.33 |
| InterlacedAR-XL | 1.0B | 256 | 10 | 3.26 | 0.52 |
| InterlacedAR-XL | 1.0B | 384 | 15 | 2.60 | 1.12 |

## Getting Started

### Requirements

- Linux with Python ≥ 3.7
- PyTorch ≥ 2.1
- NVIDIA GPUs (A100 recommended)

```bash
git clone https://github.com/Yiran-SUSTech/InterlacedAR.git
cd InterlacedAR
conda create -n interlacedar python=3.10 -y
conda activate interlacedar
pip install -r requirements.txt
```

For evaluation, also install the packages listed in [evaluations/c2i/README.md](evaluations/c2i/README.md).

### Prepare the tokenizer and data

1. Download the VQ-VAE tokenizer `vq_ds16_c2i.pt` from the [LlamaGen](https://github.com/FoundationVision/LlamaGen) model zoo and put it in `pretrained_models/`.
2. Prepare ImageNet with the standard train/val folders.
3. Extract discrete codes of the training images. Change `nproc_per_node` in the script to your number of GPUs.

```bash
bash scripts/autoregressive/extract_codes_c2i.sh \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --data-path /path/to/imagenet/train \
    --code-path /path/to/imagenet_code_c2i_flip_ten_crop \
    --ten-crop --crop-range 1.1 --image-size 256
```

<!-- TODO: add the download links of the InterlacedAR checkpoints. -->

### Training

Training uses DDP. Set `nnodes`, `nproc_per_node`, `node_rank`, `master_addr` and `master_port` in the script before running.

```bash
bash scripts/autoregressive/train_c2i.sh \
    --cloud-save-path /path/to/results \
    --code-path /path/to/imagenet_code_256_c2i_flip_ten_crop \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-model GPT-Bcond --gpt-type c2i \
    --image-size 256 --adam-block-size 8 \
    --pre_token_choose close_min \
    --freqs_cis_reorder_shceme output_reorder --interlacing_type adam \
    --use_pass_aware_adaLN --use_class_aware_adaLN \
    --global-batch-size 2048 \
    --lr 0.0001 --max-lr 1e-4 --min-lr 1e-5 --is-lr-scheduler \
    --warmup_percent 0.25 --const_percent 0 --cosine_percent 0.75 \
    --epochs 400 --ckpt-every 100 --log-every 100 \
    --no-compile
```

Add `--is-wandb-log` to log to Weights & Biases. For training on MetaX GPUs, use `scripts/autoregressive/train_c2i_metax.sh` with the same arguments.

InterlacedAR-specific options:

| Option | Description |
|:---|:---|
| `--adam-block-size` | Base block size BS of the interlacing. `8` gives 4 Level-0 tokens and 6 refinement levels on a 16×16 grid. |
| `--pre_token_choose` | How the query embedding of an unknown position is initialized from the canvas. The paper uses `close_min`. |
| `--interlacing_type` | Interlacing pattern: `adam` (default), `spin_adam` or `corner_adam`. |
| `--freqs_cis_reorder_shceme` | Whether RoPE frequencies follow the reordered sequence. The paper uses `output_reorder`. |
| `--use_pass_aware_adaLN` | Conditions the backbone on the decoding level through AdaLN. |
| `--use_class_aware_adaLN` | Conditions the backbone on the class label through AdaLN. |
| `--subpass-len` / `--subpass-num` | Split the tokens of one level into sub-passes. By default every level is decoded in one pass. |

Other options follow [LlamaGen](https://github.com/FoundationVision/LlamaGen). See `autoregressive/train/train_c2i.py` for the full list. For very large models, use `scripts/autoregressive/train_c2i_fsdp.sh` instead.

### Sampling

```bash
bash scripts/autoregressive/sample_c2i.sh \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-ckpt ./pretrained_models/<CHECKPOINT>.pt \
    --gpt-model GPT-Bcond \
    --image-size 256 --image-size-eval 256 --cfg-scale 2.0 \
    --adam-block-size 8 --pre_token_choose close_min \
    --freqs_cis_reorder_shceme output_reorder --interlacing_type adam \
    --sample-dir samples --num-fid-samples 50000
```

<!-- TODO: sample_c2i_ddp.py has no --use_pass_aware_adaLN / --use_class_aware_adaLN options yet. -->

Samples are saved to `--sample-dir` as an `.npz` file.

### Evaluation

```bash
python3 evaluations/c2i/evaluator.py VIRTUAL_imagenet256_labeled.npz <path/to/samples.npz>
```

Refer to [evaluations/c2i/README.md](evaluations/c2i/README.md) to download the reference batch `VIRTUAL_imagenet256_labeled.npz`.

## Acknowledgement

This codebase is built on [LlamaGen](https://github.com/FoundationVision/LlamaGen). The tokenizer is used unchanged.

## Citation

If you find this work useful, please cite

```bibtex
@article{placeholder2026interlacedar,
  title   = {Interlaced Autoregressive Image Generation},
  author  = {[Author One] and [Author Two] and [Author Three] and [Author Four] and [Author Five]},
  journal = {Transactions on Machine Learning Research},
  year    = {2026}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
