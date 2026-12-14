# Pre-extract discrete codes of training images
bash scripts/autoregressive/extract_codes_c2i.sh --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt --data-path /path/to/imagenet/train --code-path /path/to/ExtractedCode/imagenet_code_c2i_flip_ten_crop --ten-crop --crop-range 1.1 --image-size 384

bash scripts/autoregressive/extract_codes_c2i.sh --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt --data-path /path/to/imagenet/train --code-path /path/to/ExtractedCode/imagenet_code_c2i_flip_ten_crop_105 --ten-crop --crop-range 1.05 --image-size 384

bash scripts/autoregressive/extract_codes_c2i.sh --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt --data-path /path/to/imagenet/train --code-path /path/to/ExtractedCode/imagenet_code_256_c2i_flip_ten_crop --ten-crop --crop-range 1.1 --image-size 256


# Training on GPU (DDP)
bash scripts/autoregressive/train_c2i.sh \
    --cloud-save-path /path/to/results \
    --code-path /path/to/ExtractedCode/imagenet_code_256_c2i_flip_ten_crop \
    --image-size 256 --adam-block-size 8 --pre_token_choose close_min \
    --freqs_cis_reorder_shceme output_reorder --interlacing_type adam --use_pass_aware_adaLN --use_class_aware_adaLN \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-model GPT-Bcond --gpt-type c2i \
    --global-batch-size 2048 --min-lr 1e-5 --lr 0.0001 --max-lr 1e-4 --is-lr-scheduler --warmup_percent 0.25 --const_percent 0 --cosine_percent 0.75 --epochs 400 \
    --ckpt-every 100 --log-every 100 \
    --no-compile --is-wandb-log --wandb_offline


# Training on MetaX GPUs
bash scripts/autoregressive/train_c2i_metax.sh \
    --cloud-save-path /path/to/results \
    --code-path /path/to/ExtractedCode/imagenet_code_256_c2i_flip_ten_crop \
    --image-size 256 --adam-block-size 8 --pre_token_choose close_min \
    --freqs_cis_reorder_shceme output_reorder --interlacing_type adam --use_pass_aware_adaLN --use_class_aware_adaLN \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-model GPT-Bcond --gpt-type c2i \
    --global-batch-size 256 --min-lr 1e-5 --lr 0.0001 --max-lr 1e-4 --is-lr-scheduler --warmup_percent 0.25 --const_percent 0 --cosine_percent 0.75 --epochs 4 \
    --ckpt-every 100 --log-every 200 --num-workers 8 --prefetch_factor 8 \
    --no-compile \
    --mixed-precision bf16 --gradient-accumulation-steps 4
    # --is-wandb-log --wandb_offline


# Sampling
bash scripts/autoregressive/sample_c2i_test.sh \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-ckpt /path/to/checkpoints/<CHECKPOINT>.pt --gpt-model GPT-B \
    --image-size 256 --image-size-eval 256 --cfg-scale 2.0 --adam-block-size 8 --pre_token_choose close_min \
    --sample-dir samples --num-fid-samples 50000

bash scripts/autoregressive/sample_c2i.sh \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-ckpt /path/to/checkpoints/<CHECKPOINT>.pt --gpt-model GPT-B \
    --image-size 256 --image-size-eval 256 --cfg-scale 2.0 --adam-block-size 8 --subpass-len 1 --pre_token_choose close_min \
    --sample-dir samples --num-fid-samples 50000

bash scripts/autoregressive/sample_c2i.sh \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-ckpt /path/to/checkpoints/<CHECKPOINT>.pt --gpt-model GPT-B \
    --image-size 256 --image-size-eval 256 --cfg-scale 2.0 --adam-block-size 1 --pre_token_choose close_min \
    --sample-dir samples --num-fid-samples 50000

bash scripts/autoregressive/sample_c2i.sh \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-ckpt /path/to/checkpoints/<CHECKPOINT>.pt --gpt-model GPT-B \
    --image-size 256 --image-size-eval 256 --cfg-scale 2.0 --adam-block-size 8 --subpass-len 4 --pre_token_choose close_left_up \
    --sample-dir samples --num-fid-samples 50000

bash scripts/autoregressive/sample_c2i.sh \
    --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
    --gpt-ckpt /path/to/checkpoints/<CHECKPOINT>.pt --gpt-model GPT-B \
    --image-size 256 --image-size-eval 256 --cfg-scale 2.0 --adam-block-size 8 --pre_token_choose close_left_up \
    --sample-dir samples --num-fid-samples 50000


# Evaluation
python3 evaluations/c2i/evaluator.py \
    evaluations/c2i/VIRTUAL_imagenet256_labeled.npz \
    samples/<SAMPLES>.npz
