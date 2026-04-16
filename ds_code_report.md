# PyTorch vs DeepSpeed — Line-by-Line Comparison

> A block-by-block comparison of PyTorch baseline code and its DeepSpeed equivalent across 19 training examples in `DeepSpeedExamples/training/`.

---

## Table of Contents

1. [HelloDeepSpeed](#1-hellodeepspeed)
2. [cifar](#2-cifar)
3. [bf16_master_weight](#3-bf16_master_weight)
4. [offload_states](#4-offload_states)
5. [pipeline_parallelism](#5-pipeline_parallelism)
6. [tensor_parallel](#6-tensor_parallel)
7. [imagenet](#7-imagenet)
8. [megatron](#8-megatron)
9. [DeepSpeed-ZenFlow](#9-deepspeed-zenflow)
10. [DeepSpeed-SuperOffload](#10-deepspeed-superoffload)
11. [MoQ](#11-moq)
12. [data_efficiency](#12-data_efficiency)
13. [stable_diffusion](#13-stable_diffusion)
14. [BingBertGlue](#14-bingbertglue)
15. [BingBertSquad](#15-bingbertsquad)
16. [gan](#16-gan)
17. [DeepSpeed-Domino](#17-deepspeed-domino)
18. [autotuning](#18-autotuning)
19. [bing_bert](#19-bing_bert)

---

## 1. HelloDeepSpeed

**Files:** `train_bert.py` (PyTorch) → `train_bert_ds.py` (DeepSpeed)

### 1.1 Imports

| PyTorch | DeepSpeed |
|---------|-----------|
| `import torch` | `import torch` |
| *(none)* | `import deepspeed` |
| *(none)* | `import logging` |

- DeepSpeed adds `import deepspeed` and a `logging` module for rank-aware logging.

### 1.2 Rank-Aware Logging

| PyTorch | DeepSpeed |
|---------|-----------|
| `logger.info(...)` | `log_dist("...", ranks=[0], level=logging.INFO)` |

```python
# DeepSpeed version adds rank-aware helper
def is_rank_0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0

def log_dist(message, ranks=[], level=logging.INFO):
    my_rank = int(os.environ.get("RANK", "0"))
    if my_rank in ranks:
        logger.info(f'[Rank {my_rank}] {message}')
```

- **Why:** In distributed training, every rank prints logs. DeepSpeed convention restricts output to rank 0 only.

### 1.3 Experiment Directory Creation (Multi-Rank Safety)

| PyTorch | DeepSpeed |
|---------|-----------|
| `exp_dir.mkdir(exist_ok=False)` | `if not is_rank_0(): return exp_dir` then `exp_dir.mkdir(exist_ok=False)` |

- **Why:** Only rank 0 should create directories and write `hparams.json`; other ranks skip this to avoid race conditions.

### 1.4 Model + Optimizer Initialization

| PyTorch (`train_bert.py`) | DeepSpeed (`train_bert_ds.py`) |
|---|---|
| `model = create_model(...)` | `model = create_model(...)` |
| `model = model.to(device)` | *(not needed — engine handles placement)* |
| `optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)` | *(optimizer defined in ds_config dict)* |

```python
# PyTorch
model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# DeepSpeed — replaces both .to(device) AND optimizer creation
ds_config = {
    "train_micro_batch_size_per_gpu": batch_size,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "bf16": {"enabled": True},
    "zero_optimization": {"stage": 1, "offload_optimizer": {"device": "cpu"}}
}
model, _, _, _ = deepspeed.initialize(
    model=model,
    model_parameters=model.parameters(),
    config=ds_config
)
```

- **Training flow:** DeepSpeed wraps model, optimizer, and LR scheduler into a single engine.
- **Performance:** ZeRO Stage 1 partitions optimizer states across GPUs; CPU offloading further reduces GPU memory.
- **Memory:** Optimizer states offloaded to CPU → up to 4× reduction in GPU memory for Adam.

### 1.5 Training Loop

| PyTorch | DeepSpeed |
|---------|-----------|
| `optimizer.zero_grad()` | *(handled internally)* |
| `loss.backward()` | `model.backward(loss)` |
| `optimizer.step()` | `model.step()` |

```python
# PyTorch
optimizer.zero_grad()
loss = model(**batch)
loss.backward()
optimizer.step()

# DeepSpeed
loss = model(**batch)
model.backward(loss)
model.step()
```

- **Key difference:** DeepSpeed engine manages gradient zeroing, loss scaling (for FP16/BF16), gradient clipping, and all-reduce internally.

### 1.6 Checkpointing

| PyTorch | DeepSpeed |
|---------|-----------|
| `torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)` | `model.save_checkpoint(save_dir, client_state={'checkpoint_step': step})` |
| `model.load_state_dict(torch.load(path)["model"])` | `model.load_checkpoint(load_dir)` |

- **Distributed:** DeepSpeed saves sharded checkpoints per rank (required for ZeRO); PyTorch saves monolithic files.
- **Memory:** DeepSpeed avoids gathering all parameters to one rank during save.

### 1.7 TensorBoard (Rank Guard)

| PyTorch | DeepSpeed |
|---------|-----------|
| `summary_writer = SummaryWriter(...)` | `if is_rank_0(): summary_writer = SummaryWriter(...)` |

- Only rank 0 opens the TensorBoard writer to avoid file contention.

---

## 2. cifar

**Files:** `cifar10_tutorial.py` (PyTorch) → `cifar10_deepspeed.py` (DeepSpeed)

### 2.1 Argument Parsing

| PyTorch | DeepSpeed |
|---------|-----------|
| *(none — hardcoded values)* | `parser = argparse.ArgumentParser(...)` |
| | `parser = deepspeed.add_config_arguments(parser)` |

- DeepSpeed injects `--deepspeed`, `--deepspeed_config`, and `--local_rank` arguments automatically.

### 2.2 Distributed Initialization

| PyTorch | DeepSpeed |
|---------|-----------|
| *(single GPU: `net.to(device)`)* | `deepspeed.init_distributed()` |
| | `get_accelerator().set_device(_local_rank)` |

### 2.3 Model + Engine Initialization

```python
# PyTorch
net = Net()
net.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

# DeepSpeed
net = Net(args)  # accepts args for optional MoE
parameters = filter(lambda p: p.requires_grad, net.parameters())
ds_config = get_ds_config(args)  # programmatic config with ZeRO, FP16, scheduler
model_engine, optimizer, trainloader, __ = deepspeed.initialize(
    args=args, model=net, model_parameters=parameters,
    training_data=trainset, config=ds_config
)
```

| Aspect | PyTorch | DeepSpeed |
|--------|---------|-----------|
| DataLoader | Manual `DataLoader(batch_size=4)` | Created internally by `deepspeed.initialize()` with distributed sampler |
| Optimizer | `optim.SGD(...)` | Defined in `ds_config` dict (Adam + WarmupLR scheduler) |
| Mixed precision | None | `fp16` / `bf16` enabled via config |
| ZeRO | N/A | Configurable stage 0–3 |

### 2.4 Training Loop

```python
# PyTorch
optimizer.zero_grad()
outputs = net(inputs)
loss = criterion(outputs, labels)
loss.backward()
optimizer.step()

# DeepSpeed
outputs = model_engine(inputs)
loss = criterion(outputs, labels)
model_engine.backward(loss)
model_engine.step()
```

- DeepSpeed handles mixed-precision casting: `inputs = inputs.to(target_dtype)` before forward pass.
- `model_engine.backward()` handles loss scaling for FP16 automatically.

### 2.5 Mixture of Experts (MoE) — DeepSpeed Only

```python
# DeepSpeed version optionally wraps fc3 in MoE layer
self.moe_layer_list.append(
    deepspeed.moe.layer.MoE(
        hidden_size=84, expert=fc3, num_experts=n_e,
        ep_size=args.ep_world_size, k=args.top_k, ...
    )
)
```

- **Unique to DeepSpeed:** Native MoE support with expert parallelism, gating policies, and separate param groups.

### 2.6 Data Download Synchronization

```python
# DeepSpeed
if torch.distributed.get_rank() != 0:
    torch.distributed.barrier()    # wait for rank 0 to download
trainset = torchvision.datasets.CIFAR10(root="./data", download=True, ...)
if torch.distributed.get_rank() == 0:
    torch.distributed.barrier()    # signal others to proceed
```

- Prevents multiple ranks from corrupting data downloads simultaneously.

---

## 3. bf16_master_weight

**Files:** `train.py` (DeepSpeed-only — no PyTorch baseline)

> This example is **DeepSpeed-only**, comparing three DeepSpeed config variants for BF16 precision:
> `baseline.json`, `bf16_master_wg.json`, `bf16_full.json`.

### 3.1 Key DeepSpeed-Specific Patterns

```python
# DeepSpeed initialization
deepspeed.init_distributed()
model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model, model_parameters=model.parameters(),
    config=args.deepspeed_config
)
```

### 3.2 Config-Driven Precision Control

| Config Variant | Feature | Memory Impact |
|---|---|---|
| `baseline.json` | Standard BF16 training | FP32 master weights + FP32 optimizer states |
| `bf16_master_wg.json` | `bf16_master_weights_and_grads: true` | BF16 master weights + BF16 gradients → ~50% reduction |
| `bf16_full.json` | Above + `bf16_optimizer_states: true` | BF16 optimizer states → further ~30% reduction |

### 3.3 Training Loop

```python
# Forward
logits = model_engine(input_ids)
loss = loss_fn(logits.view(-1, vocab_size), labels.view(-1))

# Backward — uses loss.backward() NOT model_engine.backward()
loss.backward()

# Step
model_engine.step()
```

- **Note:** This example uses `loss.backward()` (standard PyTorch) rather than `model_engine.backward(loss)`. Both work; `model_engine.backward()` is needed only when DeepSpeed loss scaling is active (FP16).

### 3.4 Optional `torch.autocast` Integration

```python
if use_autocast:
    with torch.autocast(device_type="cuda", dtype=autocast_dtype):
        logits = model_engine(input_ids)
        loss = loss_fn(...)
```

- DeepSpeed's `torch_autocast` config can drive autocast externally.

---

## 4. offload_states

**Files:** `offload_states.py` (DeepSpeed-only)

> Demonstrates ZeRO-3's runtime state offloading API — no PyTorch equivalent exists.

### 4.1 ZeRO-3 Initialization with `deepspeed.zero.Init`

```python
# PyTorch equivalent: model = SimpleModel(hidden_dim).to(device)

# DeepSpeed — ZeRO-3 partitions weights at construction time
with deepspeed.zero.Init(config_dict_or_path=config_dict):
    model = SimpleModel(hidden_dim, nlayers=args.nlayers)
```

- **Memory:** Parameters are sharded across GPUs during `__init__`, never fully materialized on one device.

### 4.2 Training Step

```python
loss = model(batch[0], batch[1])
model.backward(loss)
model.step()
```

### 4.3 State Offloading (DeepSpeed-Exclusive API)

```python
# Offload states to CPU mid-training
model.offload_states(
    include=include,                           # e.g., [OffloadStateTypeEnum.hp_params]
    device=OffloadDeviceEnum.cpu,
    pin_memory=pin_memory,
    non_blocking=non_blocking
)
# GPU memory drops here — use for inference or other work

# Reload states back to GPU
model.reload_states()
```

| PyTorch Equivalent | DeepSpeed |
|----|---|
| `model.cpu()` / `model.cuda()` (moves entire model) | `model.offload_states()` (selectively offloads optimizer states, parameters, or gradients) |

- **Use case:** Temporarily free GPU memory between training steps for inference or other computations.

---

## 5. pipeline_parallelism

**Files:** `train.py` + `alexnet.py` (DeepSpeed-only)

> Pipeline parallelism has **no native PyTorch equivalent** — this is a DeepSpeed-only feature.

### 5.1 Model Decomposition for Pipeline

```python
# Standard PyTorch: monolithic AlexNet
net = AlexNet(num_classes=10)
output = net(input)

# DeepSpeed Pipeline: decompose into sequential layers
def join_layers(vision_model):
    layers = [
        *vision_model.features,        # conv layers
        vision_model.avgpool,
        lambda x: torch.flatten(x, 1), # flatten
        *vision_model.classifier,       # FC layers
    ]
    return layers

net = PipelineModule(
    layers=join_layers(net),
    loss_fn=torch.nn.CrossEntropyLoss(),
    num_stages=args.pipeline_parallel_size,     # split across N GPUs
    partition_method='parameters',
    activation_checkpoint_interval=0
)
```

- **Key constraint:** Model must be expressible as a `nn.Sequential`-style list of layers.

### 5.2 Standard vs Pipeline Training

| Standard DeepSpeed Training (`train_base`) | Pipeline Training (`train_pipe`) |
|---|---|
| `outputs = engine(inputs)` | `loss = engine.train_batch()` |
| `loss = criterion(outputs, labels)` | *(loss computed internally)* |
| `engine.backward(loss)` | *(backward computed internally)* |
| `engine.step()` | *(step computed internally)* |

```python
# Pipeline training — entire step is one call
for step in range(args.steps):
    loss = engine.train_batch()
```

- **Performance:** Micro-batches are pipelined across stages, overlapping compute on different GPUs.
- **Memory:** Each GPU holds only its assigned partition of the model.

---

## 6. tensor_parallel

**Files:** `basic_example/autotp_example.py` (DeepSpeed-only)

> DeepSpeed AutoTP automatically shards model weights across GPUs — no PyTorch equivalent.

### 6.1 Process Group Setup

```python
# Build TP + DP groups manually
tp_group, dp_group, tp_rank, dp_rank = build_tp_dp_groups(
    rank, world_size, args.tp_size, args.dp_size
)
```

### 6.2 AutoTP via Config

```python
# Standard PyTorch: no tensor parallelism support
model = AutoModelForCausalLM.from_pretrained(args.model_name)

# DeepSpeed: enable AutoTP in config
ds_config = {
    "train_batch_size": args.batch_size * args.dp_size,
    "zero_optimization": {"stage": args.zero_stage},
    "tensor_parallel": {"autotp_size": args.tp_size},  # ← key addition
    "data_parallel_size": args.dp_size,
    "bf16": {"enabled": True}
}

mpu = ModelParallelUnit(tp_group, dp_group, args.tp_size, ...)
engine, _, _, _ = deepspeed.initialize(
    model=model, optimizer=optimizer, config=ds_config, mpu=mpu
)
```

- **Memory:** Each GPU holds `1/tp_size` of weight matrices.
- **Performance:** Linear layers are column/row-sharded; all-reduce between TP ranks.

### 6.3 Input Broadcasting

```python
# TP rank 0 generates data; broadcast to other TP ranks
if tp_rank == 0:
    input_ids = torch.randint(0, vocab_size, (...), device=device)
else:
    input_ids = torch.empty((...), dtype=torch.long, device=device)

dist.broadcast(input_ids, src=tp_src_rank, group=tp_group)
```

---

## 7. imagenet

**Files:** `main.py` (hybrid — PyTorch structure with DeepSpeed engine)

### 7.1 Initialization

```python
# Manual optimizer creation (PyTorch-style)
optimizer = torch.optim.SGD(model.parameters(), args.lr, momentum=0.9, ...)
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

# Wrap with DeepSpeed — passes pre-built optimizer
model, optimizer, _, _ = deepspeed.initialize(
    model=model, optimizer=optimizer, args=args,
    lr_scheduler=None, dist_init_required=True
)
```

- Uses `deepspeed.add_config_arguments(parser)` to add DS args to standard PyTorch argparse.
- Uses `deepspeed.init_distributed()` instead of `torch.distributed.init_process_group()`.

### 7.2 Training Loop

```python
# Forward (identical)
output = model(images)
loss = criterion(output, target)

# Backward + Step (DeepSpeed replaces PyTorch's optimizer.zero_grad/step)
model.backward(loss)    # replaces: optimizer.zero_grad() + loss.backward()
model.step()            # replaces: optimizer.step()
```

### 7.3 Distributed Sampler

```python
if args.local_rank != -1:
    train_sampler = DistributedSampler(train_dataset)   # same as PyTorch
    val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=True)
```

- Data loading remains standard PyTorch — DeepSpeed doesn't override when you create your own DataLoader.

---

## 8. megatron

> **Status:** Deprecated. The README states:
> *"All future/current changes are now in [Megatron-DeepSpeed](https://github.com/deepspeedai/Megatron-DeepSpeed)."*

- Megatron-LM + DeepSpeed integration provides combined tensor, pipeline, and data parallelism.
- The core change is replacing Megatron's native optimizer with `deepspeed.initialize()` and enabling ZeRO stages.
- No source code remains in this directory — see the external repo for current examples.

---

## 9. DeepSpeed-ZenFlow

**Files:** `finetuning/finetune_llama.py` + `zf_config.json`

> ZenFlow is a DeepSpeed-only optimization; no PyTorch baseline.

### 9.1 Standard DeepSpeed Fine-Tuning Pattern

```python
model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
model_engine, optimizer, train_dataloader, lr_scheduler = deepspeed.initialize(
    args=args, model=model, model_parameters=model.parameters(),
    training_data=tokenized_dataset, collate_fn=default_data_collator
)
```

### 9.2 ZenFlow Config — The Key Difference

```json
{
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {"device": "cpu", "pin_memory": true},
    "zenflow": {
      "topk_ratio": 0.1,
      "update_interval": 4,
      "full_warm_up_rounds": 0,
      "overlap_step": true
    }
  }
}
```

| Parameter | Purpose |
|-----------|---------|
| `topk_ratio` | Only update the top 10% most important parameters each step |
| `update_interval` | Full update every 4 steps; sparse updates between |
| `overlap_step` | Overlap optimizer step with next forward pass |

- **Performance:** Reduces CPU↔GPU communication by ~90% during offloaded optimizer steps.
- **Training flow:** The training loop code is identical to standard DeepSpeed; ZenFlow optimizations are entirely config-driven.

---

## 10. DeepSpeed-SuperOffload

**Files:** `finetune_zero3.py` + shell scripts per model

> SuperOffload is a DeepSpeed-only CPU offloading engine — no PyTorch equivalent.

### 10.1 Enabling SuperOffload (Config Only)

```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true,
      "ratio": 0.90,
      "super_offload": true,
      "cpuadam_cores_perc": 0.90
    }
  }
}
```

| Parameter | Purpose |
|-----------|---------|
| `super_offload: true` | Enable SuperOffload engine (vs standard ZeRO-Offload) |
| `ratio` | Fraction of optimizer states offloaded to CPU |
| `cpuadam_cores_perc` | CPU cores allocated to Adam computation |

### 10.2 Training Script — Standard DS Pattern

```python
optimizer = DeepSpeedCPUAdam(model.parameters(), lr=0.001)

model_engine, optimizer, train_dataloader, _ = deepspeed.initialize(
    args=args, model=model, optimizer=optimizer,
    training_data=tokenized_dataset, collate_fn=default_data_collator
)

# Training loop — identical to any DeepSpeed script
for step, batch in enumerate(train_dataloader):
    batch = {k: v.to(model_engine.device) for k, v in batch.items()}
    outputs = model_engine(**batch)
    loss = outputs.loss
    model_engine.backward(loss)
    model_engine.step()
```

- **Performance:** ~50% higher throughput than ZeRO-Offload on NVIDIA GH200 Superchips.
- **Memory:** Enables full-parameter training of 70B models on 4× GH200.

---

## 11. MoQ

> **Status:** Deprecated.
> *"This folder/feature has been deprecated. Feel free to test and submit an issue if you run into errors."*

- MoQ (Mixture of Quantization) was an experimental DeepSpeed feature for progressive quantization during training.
- **Core idea:** Gradually reduce precision of model weights over training steps.
- No active source code — the approach has been superseded by newer quantization methods.

---

## 12. data_efficiency

**Files:** `gpt_finetuning/run_clm_no_trainer.py` + configs

> DeepSpeed Data Efficiency adds curriculum learning and data sampling strategies.

### 12.1 Key DeepSpeed Data Efficiency Config

```json
{
  "data_efficiency": {
    "enabled": true,
    "seed": 1234,
    "data_sampling": {
      "enabled": true,
      "num_epochs": 1,
      "num_workers": 0
    },
    "curriculum_learning": {
      "enabled": true,
      "data_cluster_path": "...",
      "curriculum_metrics": {
        "index": { "difficulty_type": "value", "clustering_type": "single_cluster" }
      }
    }
  }
}
```

### 12.2 Comparison

| Aspect | PyTorch | DeepSpeed Data Efficiency |
|--------|---------|--------------------------|
| Data ordering | Random shuffle | Curriculum learning — easy-to-hard ordering |
| Sampling | Uniform | Importance-based data sampling |
| Config | Code changes required | Config-driven via JSON |

- **Training flow:** No code changes beyond standard `deepspeed.initialize()`; all optimizations are config-driven.

---

## 13. stable_diffusion

**Files:** `train_sd_distil_lora.py` (uses HuggingFace Accelerate, not raw DeepSpeed)

### 13.1 Framework Choice

```python
# Uses Accelerate instead of raw DeepSpeed
from accelerate import Accelerator

accelerator = Accelerator(
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    mixed_precision=args.mixed_precision,
)
```

### 13.2 Comparison with Standard PyTorch Diffusion Training

| Aspect | PyTorch | Accelerate + DeepSpeed |
|--------|---------|----------------------|
| Model wrapping | `model.to(device)` | `accelerator.prepare(model, optimizer, dataloader)` |
| Backward | `loss.backward()` | `accelerator.backward(loss)` |
| Gradient accumulation | Manual step counting | `accelerator.accumulate(model)` context manager |
| Mixed precision | `torch.cuda.amp.autocast()` | Managed by Accelerator config |
| Multi-GPU | `DistributedDataParallel` | Transparent via Accelerate/DeepSpeed backend |

- **Note:** DeepSpeed can be used as the Accelerate backend, enabling ZeRO stages through Accelerate's `deepspeed_plugin`.

---

## 14. BingBertGlue

**Files:** `run_glue_classifier_bert_base.py` / `run_glue_classifier_bert_large.py`

> These scripts integrate DeepSpeed within a GLUE fine-tuning pipeline.

### 14.1 DeepSpeed Integration Points

```python
# Argument parsing with DeepSpeed config
parser = deepspeed.add_config_arguments(parser)

# Initialization
model, optimizer, _, _ = deepspeed.initialize(
    args=args, model=model,
    model_parameters=optimizer_grouped_parameters
)

# Training step
loss = model(batch)
model.backward(loss)
model.step()
```

### 14.2 Configuration

```json
{
  "train_micro_batch_size_per_gpu": 32,
  "optimizer": {"type": "Adam", "params": {"lr": 2e-5}},
  "fp16": {"enabled": true},
  "zero_optimization": {"stage": 0}
}
```

| Aspect | PyTorch Baseline | DeepSpeed Version |
|--------|-----------------|-------------------|
| FP16 | Manual Apex AMP | Config-driven via `"fp16": {"enabled": true}` |
| Distributed | `torch.distributed.launch` | `deepspeed` launcher |
| Gradient clipping | Manual implementation | `"gradient_clipping": 1.0` in config |

---

## 15. BingBertSquad

**Files:** `nvidia_run_squad_baseline.py` (PyTorch) → `nvidia_run_squad_deepspeed.py` (DeepSpeed)

### 15.1 Imports

| PyTorch | DeepSpeed |
|---------|-----------|
| `from apex import amp` | `import deepspeed` |

- DeepSpeed replaces NVIDIA Apex for mixed-precision training.

### 15.2 Distributed Initialization

```python
# PyTorch (baseline)
torch.distributed.init_process_group(backend='nccl')

# DeepSpeed
deepspeed.init_distributed(dist_backend='nccl')
parser = deepspeed.add_config_arguments(parser)
```

### 15.3 Model + Optimizer Wrapping

```python
# PyTorch + Apex
optimizer = BertAdam(optimizer_grouped_parameters, lr=args.learning_rate, ...)
model, optimizer = amp.initialize(model, optimizer, opt_level="O2")

# DeepSpeed — replaces both Apex and manual optimizer
model, optimizer, _, _ = deepspeed.initialize(
    args=args, model=model,
    model_parameters=optimizer_grouped_parameters,
    dist_init_required=True
)
```

### 15.4 Config Propagation

```python
# DeepSpeed version — config settings override CLI args
args.train_batch_size = model.train_micro_batch_size_per_gpu()
args.gradient_accumulation_steps = model.gradient_accumulation_steps()
args.fp16 = model.fp16_enabled()
args.print_steps = model.steps_per_print()
args.learning_rate = model.get_lr()[0]
```

- **Key pattern:** DeepSpeed's config becomes the single source of truth for training hyperparameters.

### 15.5 Training Loop

```python
# PyTorch + Apex
optimizer.zero_grad()
loss = model(batch)
with amp.scale_loss(loss, optimizer) as scaled_loss:
    scaled_loss.backward()
optimizer.step()

# DeepSpeed
loss = model(batch)
model.backward(loss)
model.step()
```

- DeepSpeed handles loss scaling, gradient clipping, and all-reduce internally.

---

## 16. gan

**Files:** `gan_baseline_train.py` (PyTorch) → `gan_deepspeed_train.py` (DeepSpeed)

### 16.1 Two-Model Initialization

```python
# PyTorch — standard optimizers
optimizerD = torch.optim.Adam(netD.parameters(), lr=args.lr, ...)
optimizerG = torch.optim.Adam(netG.parameters(), lr=args.lr, ...)

# DeepSpeed — wrap EACH model separately
model_engineD, optimizerD, _, _ = deepspeed.initialize(
    args=args, model=netD, model_parameters=netD.parameters(), optimizer=optimizerD
)
model_engineG, optimizerG, _, _ = deepspeed.initialize(
    args=args, model=netG, model_parameters=netG.parameters(), optimizer=optimizerG
)
```

- **Key pattern:** GANs require two separate DeepSpeed engines for Generator and Discriminator.

### 16.2 Device Handling

```python
# PyTorch
device = torch.device("cuda:0" if args.cuda else "cpu")

# DeepSpeed
torch.cuda.set_device(args.local_rank)
device = torch.device("cuda", args.local_rank)
```

### 16.3 Discriminator Training Step

```python
# PyTorch
errD_real.backward()
errD_fake.backward()
optimizerD.step()

# DeepSpeed
model_engineD.backward(errD_real)
model_engineD.backward(errD_fake)
model_engineD.step()
```

### 16.4 Generator Training Step

```python
# PyTorch
errG.backward()
optimizerG.step()

# DeepSpeed
model_engineG.backward(errG)
model_engineG.step()
```

### 16.5 Argument Parsing

```python
# PyTorch
parser = get_argument_parser()
args = parser.parse_args()

# DeepSpeed — adds DS config arguments
parser = get_argument_parser()
parser = deepspeed.add_config_arguments(parser)
args = parser.parse_args()
```

---

## 17. DeepSpeed-Domino

**Files:** `pretrain_gpt.py` + Megatron-LM submodule

> Domino is a DeepSpeed-only tensor parallelism optimization — no PyTorch equivalent.

### 17.1 Domino Integration with Megatron

```python
from domino.gpt_model import GPTModel     # Domino-patched GPTModel
from domino.training import pretrain       # Domino-patched training loop

def model_builder(pre_process=True, post_process=True):
    config = core_transformer_config_from_args(get_args())
    model = GPTModel(config, num_tokentypes=0, parallel_output=True, ...)
    return model

if __name__ == "__main__":
    pretrain(model_builder, dataset_builder, forward_step)
```

### 17.2 Key Differences from Standard Megatron

| Aspect | Standard Megatron | Megatron + Domino |
|--------|------------------|-------------------|
| Import | `from megatron.models.gpt_model import GPTModel` | `from domino.gpt_model import GPTModel` |
| Training | `from megatron.training import pretrain` | `from domino.training import pretrain` |
| TP execution | Standard all-reduce | Domino's optimized communication-computation overlap |

- **Performance:** Domino reduces communication overhead in tensor parallelism by overlapping operations.

---

## 18. autotuning

**Files:** `hf/` subdirectory with per-model test scripts

> DeepSpeed Autotuning automatically searches for optimal training configurations.

### 18.1 Usage

```bash
# Without DeepSpeed
./test_tune.sh 0      # vanilla HuggingFace

# With DeepSpeed (manual ZeRO stage selection)
./test_tune.sh z1     # ZeRO stage 1

# With DeepSpeed Autotuning
./test_tune.sh tune   # auto-search optimal config
```

### 18.2 What Autotuning Searches

| Parameter | Search Space |
|-----------|-------------|
| ZeRO stage | 0, 1, 2, 3 |
| Micro-batch size | 1 → max that fits in memory |
| Gradient accumulation | 1 → N |
| Communication overlap | On/Off |

### 18.3 Results (from README)

| Model | Baseline (HF) | HF + DS Manual | HF + DS Autotuning | Speedup |
|-------|---------------|----------------|---------------------|---------|
| GPT2-large | 27.87 samples/s | 56.80 samples/s | 69.06 samples/s | **2.48×** |
| GPT2-xl | Not runnable | 27.46 samples/s | 27.50 samples/s | **∞** |
| DeBERTa 1.5B | Not runnable | 140.59 samples/s | 162.40 samples/s | **∞** |

- **Key insight:** Autotuning enables running models that don't fit in a single GPU with vanilla PyTorch.

---

## 19. bing_bert

**Files:** `deepspeed_train.py` (DeepSpeed pre-training script)

> Large-scale BERT pre-training with DeepSpeed. No standalone PyTorch baseline exists in this directory.

### 19.1 Initialization

```python
deepspeed.init_distributed(dist_backend='nccl')

# Model creation + DeepSpeed wrapping
model.network, optimizer, _, _ = deepspeed.initialize(
    args=args, model=model.network,
    model_parameters=optimizer_grouped_parameters
)
```

### 19.2 Config Propagation Pattern

```python
# Pull all training params from DeepSpeed engine
args.train_micro_batch_size_per_gpu = model.network.train_micro_batch_size_per_gpu()
args.gradient_accumulation_steps = model.network.gradient_accumulation_steps()
args.fp16 = model.network.fp16_enabled()
args.use_lamb = (model.network.optimizer_name() == deepspeed.runtime.config.LAMB_OPTIMIZER)
```

### 19.3 Training Loop

```python
loss = model.network(batch)

# Prefetch next batch while backward is running
pretrain_dataset_provider.prefetch_batch()

model.network.backward(loss)

if model.network.is_gradient_accumulation_boundary():
    update_learning_rate(args, config, global_step, optimizer)
    model.network.step()
else:
    model.network.step()  # micro-step (no optimizer update)
```

- **Key pattern:** `is_gradient_accumulation_boundary()` checks if this micro-step completes a full gradient accumulation cycle.

### 19.4 Checkpointing

```python
# Save
model.network.save_checkpoint(PATH, ckpt_id, checkpoint_state_dict)

# Load
_, checkpoint_state_dict = model.network.load_checkpoint(PATH, ckpt_id)
```

### 19.5 1-Bit Adam / 1-Bit LAMB Support

```python
# Special handling for compressed optimizers
if deepspeed_config["optimizer"]["type"] in ["OneBitAdam", "OneBitLamb", "ZeroOneAdam"]:
    # Provide momentum masks for parameters with constant zeros
    # (e.g., position embeddings beyond training seq length)
    optimizer_grouped_parameters.append({
        'params': [need_mask_p[i]],
        'weight_decay': need_mask_decay[i],
        'exp_avg_mask': masks[i]   # ← DeepSpeed-specific parameter
    })
```

- **Performance:** 1-Bit Adam reduces communication by ~5× through error-compensated compression.

---

## Summary — Universal DeepSpeed Integration Pattern

Across all 19 examples, the transformation from PyTorch to DeepSpeed follows a consistent pattern:

| Step | PyTorch | DeepSpeed |
|------|---------|-----------|
| **1. Import** | — | `import deepspeed` |
| **2. Args** | `argparse` | `deepspeed.add_config_arguments(parser)` |
| **3. Distributed** | `torch.distributed.init_process_group()` | `deepspeed.init_distributed()` |
| **4. Model + Optimizer** | `model.to(device)` + `torch.optim.Adam(...)` | `deepspeed.initialize(model=model, config=ds_config)` |
| **5. Forward** | `output = model(input)` | `output = engine(input)` |
| **6. Backward** | `loss.backward()` | `engine.backward(loss)` |
| **7. Step** | `optimizer.step()` | `engine.step()` |
| **8. Checkpoint** | `torch.save(model.state_dict(), path)` | `engine.save_checkpoint(dir)` |

**What DeepSpeed manages automatically:**
- Mixed precision (FP16/BF16) with dynamic loss scaling
- Gradient accumulation and micro-batching
- ZeRO optimizer state partitioning (stages 1–3)
- CPU/NVMe offloading
- Gradient clipping
- Distributed communication (all-reduce, all-gather)
- Learning rate scheduling
