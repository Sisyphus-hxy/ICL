# E4-Chain · Latent Residual Behavior Transfer

E4 learns an offline action representation on **BPP-LIBERO-Gen Chain**. Stage A teaches a latent to reconstruct expert motion. Stage B learns to predict that latent from 64 frames of donor RGB. Stage C changes the donor latent using the two scenes' initial object poses. The action decoder accepts one tensor, `Z_demo + delta`. The decoder and the RGB encoder have their own E4 weights.

The [pre-training audit](REPORT.md) describes the historical 2×2 run.

## Data

The pinned [official HDF5 release](https://huggingface.co/datasets/austinpatel/libero_gen_goal_chain_hdf5/tree/3f5d3ae4d8c9b9270afe0b73974f67e80fa4401d/demonstration_data) contains 21 first-step, 146 second-step and 144 full-chain training archives. The 10 selected-view tasks are held out. Counts here refer to official task IDs, including numbered second-step variants. The local `catalog.json` records the size and LFS SHA-256 of each published archive. The loader also checks the upstream Chain training YAML and BDDL metadata.

The archive command downloads training files, resumes partial transfers and verifies SHA-256. It recognizes byte-identical stock archives. From the repository root on this server, use the shell's setcy proxy for downloads.

```bash
bash -ic 'setcy && python -u -m e4_chain.archives'
bash e4_chain/run.sh prepare --follow
bash e4_chain/run.sh cache --follow
```

Preparation and cache extraction can run in separate terminals during downloads. Source archives stay under `bpp/datasets/libero/`. Derived data and weights live under `e4_chain/outputs/`.

The episode HDF5 files link to the official training views using paths relative to each episode file. When copying to a different project root, keep the repository-relative directory layout and dereference filesystem symlinks in the raw views (`rsync -aLR`). Stages A/B/C can run directly from the prepared tasks, indexes and feature bank.

To extract features from RGB or run the checkpoint reload check in a new checkout, install the frozen encoder source at `vjepa_probe/third_party/vjepa2` using commit `204698b45b3712590f06245fbfba32d3be539812` of [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2). Place the [official ViT-B checkpoint](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt) in `vjepa_probe/checkpoints/`. The cache command verifies its SHA-256 before encoding.

* Every successful demonstration with agent-view RGB and OSC actions has a row in `episodes.json`. The per-task HDF5 keeps native actions, EEF, finger state, object pose tracks and an external link to the original demo. The task index retains ordered execution steps, E0 motion segments, gripper windows and observation/action lag. Segment boundaries come from recorded motion and contact proxies.
* Pairs are ordered and confined to one official task, procedure and fold. Generated procedures use the generator's ordered steps. Human procedures additionally match observed anchor order and closure count. A different layout requires a maximum named-body translation above 0.1 mm or a rotation above 0.001 rad. Repeated layouts and actions stay together. About 10% of each task's layouts form internal validation where sufficient layouts exist.
* `train_pairs.npy`, `val_pairs.npy` and the summary tables describe cross-layout pairs. For new Stage C and joint runs the training sampler also gives each donor one candidate with exactly the same episode ID. It samples uniformly from that donor's candidates, so a donor with 44 cross-layout partners draws itself with probability 1/45. Validation uses the original cross-layout index. Resuming a checkpoint restores its sampling policy.
* JEPA uses the frozen V-JEPA 2.1 ViT-B/16 EMA encoder, 64 canonical agent-view frames at 384 px and BF16. E2 reduces the encoder's 24×24 patch grid to 8×8. E4 stores the complete FP16 tensor with shape `(32, 8, 8, 768)` in `outputs/spatial_8x8/features/<archive-sha>/<demo>.npy`. The behavior encoder projects each of the 64 positions from 768 to 48 channels and concatenates them in grid order for the frame projection. The cache command can reuse verified E2 features. The Slurm job uses `--from-rgb` to encode all source videos and can resume from verified files in the new cache. Per-task counts are in `outputs/spatial_8x8/tasks/<view>/<task>/features.json`.

These commands audit the prepared data and features and write `data_audit.json` and `cache_audit.json` under `outputs/spatial_8x8/`.

```bash
env/train/e4_chain/bin/python -m e4_chain.audit
env/train/e4_chain/bin/python -m e4_chain.audit --cache
```

## Training and checks

From the repository root, submit all three stages as a single four-GPU Slurm job:

```bash
mkdir -p e4_chain/outputs/spatial_8x8/training
sbatch e4_chain/train.sbatch
```

To release the GPUs between extraction and training, submit the two jobs with a Slurm dependency. The cache job exits successfully after the full feature audit. The training job resumes existing stage checkpoints.

```bash
cache_job=$(sbatch --parsable --job-name=e4-cache e4_chain/train.sbatch cache)
sbatch --dependency="afterok:$cache_job" --kill-on-invalid-dep=yes --job-name=e4-train --cpus-per-task=16 e4_chain/train.sbatch train
```

Slurm writes `e4_chain/outputs/spatial_8x8/training/slurm-<jobid>.log`. The job runs A, extracts and verifies the 8×8 cache, runs B and C, and checks the best checkpoints. During extraction each GPU claims one HDF5 archive at a time. Eight episode workers read, resize and encode independent videos on separate CUDA streams sharing the frozen weights. Set `--workers-per-gpu` on the cache command to adjust this count. Training uses 64 samples per GPU and resumes a stage when its `last.pt` is present. To run individual stages directly:

```bash
bash e4_chain/run.sh A
bash e4_chain/run.sh B
bash e4_chain/run.sh C
OMP_NUM_THREADS=2 env/train/e4_chain/bin/python -m e4_chain.check
```

The launcher uses the local `env/train/e4_chain` Python and selects up to four idle RTX PRO 6000 Blackwell or RTX 6000D cards within the visible allocation. It checks BF16 matrix multiplication on each device. Set `E4_GPU_UUIDS` to two to four comma- or space-separated GPU UUIDs to choose the cards. New runs default to a global batch of 256, split evenly across ranks (64 per GPU on four GPUs). An explicit `--batch-size` is per GPU. A plain `--resume` restores the batch size of the existing checkpoint. Training uses BF16 autocast, NCCL DDP and FP32 AdamW weights.

The training bank holds the labels, geometry and (for B/C) full 8×8 video features in GPU memory. The 15,550 FP16 feature tensors occupy 45.56 GiB per GPU. Each step uploads sample indices and gathers the selected rows on-device. With 13,995 training episodes and a global batch of 256, A and B each perform 55 optimizer updates per epoch, including the last partial batch. Stage C uses only donors with eligible partners.

| Stage | Planned epochs | Peak LR | Cosine floor | Gradient clip (norm) | Optimizer updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 50 | 2e-4 | 2e-5 | 1.0 | 2,750 |
| B | 35 | 1e-4 | 1e-5 | 1.0 | 1,925 |
| C | 70 | 1e-4 | 1e-5 | 0.5 | 3,850 (13,995 training donors including self-pairs) |

All stages use AdamW with betas (0.9, 0.999), weight decay 0.01 and BF16 autocast. The LR increases linearly for the first 5% of optimizer updates (rounded up), then follows a cosine decay to the floor on the final update. The log reports the actual number of updates per epoch and times for training, validation with frozen-parameter checks, and checkpoint writes. Validation runs every epoch. Stage B/C start from the best validation checkpoint of the preceding stage.

For an intermediate review, `bash e4_chain/run.sh C --stop-after-epoch 20` saves progress at epoch 20 on the planned 70-epoch schedule. Continue with `bash e4_chain/run.sh C --resume`. The scheduled checkpoint records its planned horizon and completed update count. Older constant-LR checkpoints resume with their original optimizer settings.

To compare both batch sizes on a prepared bank, use `bash env/train/run_ddp.sh -m -- e4_chain.bench`. Set `E4_OUTPUT_ROOT` to use an isolated bank directory. The benchmark times the A/B/C model, objective, backward, clipping, DDP and AdamW steps. It samples with replacement and writes no checkpoint. The optional `--synthetic-features` flag uses in-memory random video features for B/C while keeping the trajectories and partner lists from the bank.

| Stage | Updated weights | Objective |
| --- | --- | --- |
| A | Action Encoder, Decoder | Reconstruct the 192-step, 7D OSC action sequence. Auxiliary outputs reconstruct relative EEF pose and two measured finger positions. |
| B | RGB Behavior Encoder | Match the frozen action teacher's tokens and decode the donor GT actions and auxiliary trajectory. |
| C | Two-layer residual Transformer | For cross-layout pairs, match the query action teacher, decode query actions and auxiliary trajectory, and penalize squared residual magnitude with weight 0.02. A self-pair trains the predicted residual directly against zero with mean squared error. |

Each latent has 24 ordered tokens of width 32. The action encoder embeds eight-step blocks and applies three temporal Transformer layers. The behavior encoder applies four temporal layers to the frozen features. The decoder uses four temporal layers of width 192 followed by an eight-step output head. The residual Transformer reads donor tokens and corresponding named initial geometry, with a zero-initialized output projection. Query actions enter only the teacher and training loss. Train-fold statistics normalize continuous signals.

Within each stage directory, `checkpoints/epoch_NNNN.pt` stores a full training snapshot every 10 epochs, at the final epoch and at an explicit `--stop-after-epoch` boundary. For B these epochs are 10, 20, 30 and 35. `metrics.json` updates every epoch. At each save, `last.pt` points to the latest snapshot and `best.pt` to the lowest validation loss seen so far. If the best epoch fell between saves, its weights and optimizer state are held in memory until the boundary and saved in `checkpoints/best_epoch_NNNN.pt`. Each successor loads its predecessor's `best.pt`.

Use `bash e4_chain/run.sh B --resume` to continue from the last saved epoch, or pass `--run PATH` consistently to train a separate run. Resume validates the data and pair indexes, geometry slots, feature recipe, parent checkpoint hash, world size and optimizer settings. Epoch-derived shuffles and partner draws are reproducible.

The checks include validation action error (also the latter half of the trajectory), gripper sign accuracy, EEF error, latent alignment, residual magnitude, gradients and frozen parameter hashes. The Stage C metrics also record the uncorrected donor error on the same pairs. The reload check decodes one held-out double-step pair, verifies frozen weights against the parent checkpoint and feeds the predicted pose plan into the original E0 tracker for one control calculation.

For offline inference, load `C/best.pt` into `Chain(len(ck["lineage"]["geometry"]))`, set `eval()`, and use `scene_geometry` to put both reset layouts in the checkpoint's body order. With float32 tensors, the complete action path is

```python
with torch.no_grad():
    prediction, donor_latent, residual = model.predict(donor_features, donor_geometry, query_geometry)
    trajectory = prediction * ck["std"] + ck["mean"]
    query_actions = osc(trajectory)  # (batch, 192, 7), native OSC units on a uniform time grid
```

## E4-Simplified · RGB Behavior Latent + Joint Residual Transfer

The independent [configuration](simplified.json) starts Stage 1 from scratch. It runs 50 epochs of 192-step, seven-channel normalized OSC reconstruction from all 13,995 training RGB demonstrations. The frozen 64-frame JEPA patches come from the existing 8×8 bank. The Behavior Encoder recomputes 24 unit-RMS latent tokens of width 32 on every forward pass.

Stage 2 initializes the Behavior Encoder and shared Decoder from Stage 1's best validation checkpoint. The current query is the first recorded upright agent-view RGB frame and synchronous proprioception (XYZ, rotation-6D, two finger positions), paired with the existing whole-episode target. Proprioception statistics use only training episodes. The Observation Encoder produces 16 image tokens and one robot token. Transfer concatenates the projected donor tokens with those observation tokens, applies two self-attention layers, and projects the first 24 outputs to the residual. Its zero-initialized output head gives an exact identity at initialization. The Decoder accepts only the 24 latent tokens.

The 30-epoch joint objective is normalized query action MSE + 0.5 × demo action MSE + 0.001 × mean relative residual energy. Each example divides its correction energy by its detached donor energy. Cross-layout and identity training pairs use this same loss. Official held-out tasks stay outside both stages. Internal validation covers all 1,555 validation demos for Stage 1 and all 6,180 indexed cross-layout pairs for Stage 2.

The pinned archives record their first image after the first native action (`action_offset=1`). The existing 192-step target includes that action. The offline comparison therefore measures whole-trajectory reconstruction and transfer from the first available view.

From the repository root, submit both stages on four GPUs with the command below. To use two GPUs, add `--gres=gpu:2` after `sbatch`. Each allocation uses global batch 256, BF16, AdamW, 5% warmup, cosine decay and norm clipping at 1.0. Stage 1 peaks at 2e-4. Stage 2 peaks at 2e-5 for Behavior Encoder, 1e-5 for Decoder and 1e-4 for Transfer and Observation Encoder.

```bash
mkdir -p e4_chain/outputs/spatial_8x8/training/simplified
sbatch e4_chain/simplified.sbatch
```

The launcher resumes from each stage's own `last.pt`. To run a single stage, append `--stage stage1` or `--stage stage2` to the submission. The output root is `outputs/spatial_8x8/training/simplified/`. Each stage saves its gradients, metrics, checkpoints and reloaded-best `offline_validation.json`. For Stage 2 compare `selected.query_osc7_mae` and `selected.zero_query_osc7_mae` (native action units, identical pairs). The corresponding normalized errors are `query_mse` and `zero_query_mse`.

Both stages visit every training donor each epoch. The last batch is partial, with the same minimal DDP rank padding as the original E4 trainer. To check the Stage 1 handoff, query-only gradients and fresh demo encodings independently, run `env/train/e4_chain/bin/python -m unittest e4_chain.test_simplified`.

For offline inference on CUDA, supply an upright uint8 demo video, a batch of upright uint8 query images in BHWC format and raw 11D proprioception. The two observation tensors should already be on the model device. The demo helper uses the existing canonical 64-frame sampling and frozen encoder preprocessing.

```python
import torch
from e4_chain.simplified_model import JointTransfer, demo_features_from_rgb
from vjepa_probe.vjepa_common import load_encoder

ck = torch.load("e4_chain/outputs/spatial_8x8/training/simplified/stage2/best.pt",
                map_location="cpu", weights_only=True)
model = JointTransfer().cuda().eval()
model.load_state_dict(ck["model"])
features = demo_features_from_rgb(load_encoder("cuda"), upright_demo_video)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    actions, _, _ = model.predict(features, query_rgb, query_proprio)
    native_osc = actions * ck["std"].cuda() + ck["mean"].cuda()
```

The Simplified simulator evaluation runs all ten held-out Chain tasks and all 50 official layouts per task. After 12 open-gripper warmup ticks it takes a single 128 px agent-view image and synchronized proprioception. It predicts one 192-step OSC sequence per layout and resamples it to the donor video's duration at 20 Hz. Each rollout checks its post-warmup simulator state against the state used for inference and stops at full BDDL success, the end of the sequence, or 550 control ticks.

```bash
(source env/libero/activate.sh && python -m e4_chain.simplified_eval observations --workers 6)
(source env/train/common.sh && "$E4_PYTHON" -m e4_chain.simplified_eval plans)
(source env/libero/activate.sh && OPENBLAS_NUM_THREADS=1 python -m e4_chain.simplified_eval rollouts --workers 20)
```

The first command uses EGL rendering, the second uses a BF16 CUDA GPU, and the third uses CPU physics. Results are in `outputs/spatial_8x8/evaluation/simplified/liberogen_goal_chain/` under `test_summary.json`, `rollout_results.csv` and the individual task/layout directories.

### Native 16-step joint training

The native chunk configuration loads the best RGB-to-action Stage 1 checkpoint from `training/simplified/stage1/best.pt`. All four Stage 2 modules train for 80 epochs. The donor reconstruction still uses the shared 192-step decoder. For the query, two trainable readout tokens attend to all 24 corrected latent tokens through the same decoder and produce 16 native 7D OSC commands. Each step recomputes the donor latent from frozen JEPA patches.

Each training query uses the upright agent-view image and proprioception at frame `t`. The action window starts at `t + action_offset` and contains 16 consecutive controls. Each query episode has its own shuffled list of complete window starts. Both ranks share the draws, and epoch checkpoints save the per-episode visit counts. Sampling prefers eligible partners with unused starts. The 6,180 validation pairs keep their windows fixed for the learned and zero-residual comparisons.

```bash
run=e4_chain/outputs/spatial_8x8/training/simplified_chunk16
mkdir -p "$run"
sbatch --job-name=e4-joint16 --gres=gpu:2 --cpus-per-task=32 --mem=120G \
  --time=12:00:00 --output="$run/slurm-%j.log" e4_chain/simplified.sbatch \
  --config e4_chain/simplified_chunk16.json
```

For a single rollout, pass `--policy simplified_chunk16` to both the `prompt` and `rollout` modes of `e4_chain.live_rollout`. The policy executes the first 12 commands of each chunk and reads the latest observation for its next prediction.

The `simplified_chunk16_clip` variant fine-tunes a pretrained OpenAI CLIP ViT-B/16 on the current agent-view image. Its 14 × 14 patch grid is pooled to 4 × 4 and projected to 16 observation tokens. The proprioception token joins these in the transfer transformer. Stage 2 loads the same best RGB Stage 1 Behavior Encoder and Action Decoder. The ViT peak LR is 1e-5, with 1e-4 for the visual projection, proprioception and transfer. On one BF16 GPU, four microbatches of 64 contribute to each optimizer update.

```bash
run=e4_chain/outputs/spatial_8x8/training/simplified_chunk16_clip
mkdir -p "$run"
sbatch --job-name=e4-joint16-clip --gres=gpu:1 --cpus-per-task=20 --mem=100G \
  --time=24:00:00 --output="$run/slurm-%j.log" e4_chain/simplified.sbatch \
  --config e4_chain/simplified_chunk16_clip.json
```

Use `--policy simplified_chunk16_clip` with `e4_chain.live_rollout` for this checkpoint. The official Chain evaluator accepts `--checkpoint "$run/stage2/best.pt"` after offline validation and can reuse the existing native-chunk JEPA prompts.

### BPP query sampling

`simplified_chunk16_clip_bpp.json` enables the LIBERO-Gen Chain BPP query sampler. At archive index `t`, the Query encoder sees both `agentview_rgb` and `eye_in_hand_rgb` and synchronized proprioception at `[max(0,t-1), t]`. The two frames are one 20 Hz control tick apart. A shared CLIP ViT encodes all four images with learned camera and time embeddings. Demo encoding still uses the 64-frame agent-view JEPA prompt.

All episode indices, including the last, are eligible. The 16 OSC action labels start at the same archive index `t`, with the last recorded action repeated past the episode boundary. This follows BPP's archive convention even for episodes marked `action_offset=1`. Both the training sampler and the fixed validation windows use this rule. The simulator buffers every environment step, uses the last two warmup observations for the first query, and reads both cameras again after each 12 executed actions.

Select `--config e4_chain/simplified_chunk16_clip_bpp.json` for Stage 2 and `--policy simplified_chunk16_clip_bpp` for prompt preparation and rollout. The checkpoint directory is `training/simplified_chunk16_clip_bpp/stage2`. On one GPU a microbatch of 16 windows contains 64 images, and 16 accumulation steps give a global batch of 256 windows.

### BPP windows reused every epoch (5430)

Use `simplified_chunk16_clip_bpp_fixed.json` to draw the train and validation windows once with seed 42. The ordered lists `train.json` and `val.json` identify each demo, query and zero-based query start frame. They live beside `manifest.json` in `outputs/spatial_8x8/query_windows/bpp/seed42/<recipe-hash>/`. The manifest records the split hashes, camera and action timing, array shapes and train-fold proprioception statistics. Each array stores all train rows followed by all validation rows in the listed order.

Each GPU process preloads its own shard of both splits into pinned host RAM. Every epoch and restart uses the same pairs, frames and order. More epochs revisit those examples. The seed, data index, sampling recipe and global batch determine cache identity. Changing the LR, epoch count or number of ranks reuses the window files. The optimizer and checkpoint still follow the training configuration's resume rules. The Behavior Encoder computes fresh latents from the frozen JEPA features at each step.

```bash
(source env/train/common.sh && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$E4_PYTHON" -m e4_chain.fixed_windows)
run=e4_chain/outputs/spatial_8x8/training/simplified_chunk16_clip_bpp_fixed
mkdir -p "$run"
sbatch --job-name=e4-bpp-fixed42 --gres=gpu:2 --cpus-per-task=32 --mem=128G \
  --time=24:00:00 --output="$run/slurm-%j.log" e4_chain/simplified.sbatch \
  --stage stage2 --config e4_chain/simplified_chunk16_clip_bpp_fixed.json
```

The first Stage 2 launch loads the selected RGB Stage 1 encoder and decoder. Subsequent launches resume this fixed-window run's own checkpoint. For rollout, use `--policy simplified_chunk16_clip_bpp_fixed`.

### Unique BPP training starts across epochs

Use `simplified_chunk16_clip_bpp_unique.json` for 80 epochs of joint training with seed 42. Each epoch consumes 14,080 windows. Each training `(query episode, start frame)` occurs at most once across the 80 lists, including batch padding. Different start frames may share some of their 16 action labels. If a donor exhausts every legal partner, another training donor with remaining starts fills its slot. Validation reuses the same 6,180 windows as job 5430.

`python -m e4_chain.epoch_windows --plan-only` writes the complete schedule under `query_windows/bpp/seed42/<recipe-hash>/`. Each row of `epoch_001.json` through `epoch_080.json` is `[demo_index, query_index, start_frame]`; `episodes.json` maps indices to episode IDs. Running the same command without `--plan-only` reads source episodes in order and packs the selected windows into four lossless shards per epoch. Each GPU reads its current shard sequentially into RAM. A resumed checkpoint selects the next epoch's list.

```bash
(source env/train/common.sh && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$E4_PYTHON" -m e4_chain.epoch_windows)
run=e4_chain/outputs/spatial_8x8/training/simplified_chunk16_clip_bpp_unique
mkdir -p "$run"
sbatch --job-name=e4-unique-4gpu --gres=gpu:4 --cpus-per-task=24 --mem=128G \
  --time=24:00:00 --output="$run/slurm-%j.log" e4_chain/simplified.sbatch \
  --stage stage2 --config e4_chain/simplified_chunk16_clip_bpp_unique.json
```

Four ranks each accumulate four microbatches of 16 windows per optimizer step (global batch 256). The matching rollout policy is `simplified_chunk16_clip_bpp_unique`.

## Joint action training

From the repository root, run `sbatch --job-name=e4-joint --cpus-per-task=16 e4_chain/train.sbatch joint`. A fresh run uses the existing 64-frame feature bank and starts from the selected `spatial_8x8/training/joint/best.pt`, falling back to `C/last.pt` for a first Joint run. On four allocated GPUs, `bash e4_chain/run.sh joint` runs the same trainer directly. The Slurm entry point resumes the latest epoch under `training/joint_fixed_frame/`. Use `--parent PATH` and `--output DIR` with the Python trainer to set these paths explicitly.

For new runs, all auxiliary EEF labels use one fixed workspace frame. Its origin and orientation come from the first recorded EEF pose of the lexicographically first training episode. Each archived episode's local waypoints are transformed into that frame before applying the pretrained train-fold normalization. The checkpoint stores the reference in `config.pose_frame` as XYZ plus an XYZW quaternion. The tracker transforms predictions back to world coordinates using this same reference. Older checkpoints use the historical live EEF pose after warmup as their rollout reference.

Each step encodes the donor RGB features with the current Behavior Encoder. Each demo latent is scaled to unit RMS across its 24 × 32 entries before either decoding or transfer. The Transfer Transformer starts with the Stage C backbone and a zero output projection. The shared decoder takes the demo latent for reconstruction and the sum of demo latent and residual for the query. GTs for both layouts enter the losses.

Both branches use the train-fold normalization and the Stage A seven-channel OSC loss, including the signed gripper. The auxiliary pose and finger losses retain their E4 weights. Quaternion error takes the smaller squared distance to the two equivalent signs. Cross-layout pairs weight query, demo and relative squared residual losses by 1, 0.5 and 0.001. The residual penalty uses a detached demo energy per example. A self-pair contributes the mean squared predicted residual plus 0.5 times the demo reconstruction loss. At inference the Transfer Transformer predicts the residual for every input.

The default run trains for 25 epochs with 64 pairs per rank, BF16 and AdamW. Peak LRs are 2e-5 for Behavior Encoder, 1e-4 for Transfer and 1e-5 for Decoder. Each follows 5% linear warmup and cosine decay to one tenth of its peak. Training draws one eligible query per donor each epoch, as in Stage C. Validation scores every pair in the existing validation index exactly once. The official held-out tasks remain separate from this within-task layout validation.

`metrics.json` in the run directory records train and validation losses, the residual/demo RMS ratio and validation scores with the residual enabled and zeroed. `best.pt` minimizes validation query transfer loss. At completion the trainer reloads it, repeats validation and writes `offline_validation.json`. For a new run this includes the parent's native-action errors, the zero-initialized Joint baseline in the new pose frame, and measured parameter changes. Load joint weights into `JointChain(len(ck["lineage"]["geometry"]))` from `e4_chain.model` and call `eval()` and `predict` as in the example above to apply the training-time latent scaling.

## Closed-loop query policy

Submit `sbatch e4_chain/live_train.sbatch` from the repository root after creating `e4_chain/outputs/spatial_8x8/training/live_query_scratch/` for Slurm logs. A fresh run loads only the frozen Behavior Encoder from `training/joint/best.pt` and computes the demonstration latents from the existing V-JEPA features. It initializes the query observation encoder, Transfer, action Decoder and optimizer from scratch. The default is 40 epochs on two GPUs with global batch 256. Checkpoints and offline validation belong to `training/live_query_scratch/`. Resubmitting with the same settings resumes that run from its own `last.pt`.

The live trainer also accepts a larger total `--epochs` on resume. It restores the model, optimizer and history, then decays each restored learning rate to its original cosine floor over the remaining updates. To continue the 80-epoch run forked from job 5408, use `sbatch --output=e4_chain/outputs/spatial_8x8/training/live_query_scratch_80/slurm-%j.log e4_chain/live_train.sbatch --epochs 80 --output e4_chain/outputs/spatial_8x8/training/live_query_scratch_80`.

The query follows the LIBERO-Gen Chain BPP interface. At a policy decision it supplies the last two observations from the front and wrist cameras, EEF position, EEF orientation in rotation-6D and both finger positions. The decoder sees query observations even when the latent correction is zero. Self-pairs supervise the residual against zero and still train the decoder on the current action window. Training uses native-rate 16-action windows and the recorded observation-to-action offset for each episode. Validation uses cross-layout pairs.

At 20 Hz the rollout predicts 16 ten-dimensional commands, converts the first 12 to native seven-dimensional delta OSC, and replans from fresh observations. Each rollout uses the frozen E4 single-camera demonstration prompt. The query adapter accepts the five BPP observation keys and returns `{"action": tensor[B,16,10]}`. To run one official held-out layout, first prepare its demonstration features on an allocated GPU, then run the simulator. For example:

```bash
task=open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove
(source env/train/common.sh && "$E4_PYTHON" -m e4_chain.live_rollout prompt --task "$task" --layout 0)
(source env/libero/activate.sh && OMP_NUM_THREADS=2 python -m e4_chain.live_rollout rollout --task "$task" --layout 0)
```

The per-layout result records the checkpoint and prompt hashes, executed steps, policy decision steps and LIBERO goal success. The following section documents the older reset-conditioned whole-plan policy.

## LIBERO-Gen Chain test

The test uses all ten tasks in BPP's `libero_goal_chain_selected_view`, each with 50 official query initial states. E4 and the BPP demo baseline both use a demonstration prompt without text. Query `i` takes the 64-frame agent-view clip of `demo_(i % 10)` from that task's official prompt archive. Transfer uses the recorded donor reset geometry and the query simulator's reset geometry. Two GPUs split the tasks evenly and predict all 500 plans with the selected Joint checkpoint. Each simulation starts with 12 open-gripper warmup steps and gets up to 550 policy steps at 20 Hz. LIBERO evaluates the complete BDDL goal.

The default `native_osc` executor sends the six decoded OSC controls and signed gripper command. It interpolates the motion channels over the donor RGB frame count, uses the nearest decoded gripper command, and stops when that sequence ends or the episode succeeds or reaches the step limit. The `pose_tracker` executor follows the auxiliary EEF predictions with live EEF feedback. It delivers at most one gripper transition per tick and checks path progress before releasing near a waypoint.

From the repository root, use the simulation environment for layouts and physics, and the training environment on two allocated GPUs for plan prediction.

```bash
(source env/libero/activate.sh && python -m e4_chain.eval_chain layouts)
(source env/train/common.sh && "$E4_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=2 -m e4_chain.eval_chain plans)
(source env/libero/activate.sh && OPENBLAS_NUM_THREADS=1 python -m e4_chain.eval_chain rollout --execution native_osc --workers 10)
(source env/libero/activate.sh && OPENBLAS_NUM_THREADS=1 python -m e4_chain.eval_chain rollout --execution pose_tracker --workers 10)
```

All stages accept `--checkpoint PATH --output DIR` to pin the model and plan cache. The default checkpoint is the fixed-frame run's best checkpoint when available, followed by the original Joint best. Under `outputs/spatial_8x8/evaluation/<checkpoint directory>/liberogen_goal_chain/`, both executors share the per-task plans. Results live under `execution/<executor>/`, with configuration and plan fingerprints, per-layout records, `rollout_results.csv` and `test_summary.json`. The original tracker results remain at the historical run root. Each rollout checks its live reset poses and donor index against the plan.
