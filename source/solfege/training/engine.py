"""Shared pretraining and fine-tuning loop."""

from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from pathlib import Path
import math
import time
import torch

from solfege.training.core.checkpoint import FORMAT, load_checkpoint, save_checkpoint
from solfege.training.core.data import collate
from solfege.training.core.objective import objective_terms
from solfege.training.core.schema import TrainingProgress, validate_config
from solfege.training.io import canonical, write
from solfege.training.conditional.stream import SamplingExhausted as ConditionExhausted
from solfege.training.joint_data.stream import SamplingExhausted as JointExhausted


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def make_optimizer(model, config):
    groups = [
        dict(params=[], weight_decay=0.0, my_lr_scale=1.0),
        dict(params=[], weight_decay=0.0, my_lr_scale=2.0),
        dict(params=[], weight_decay=config.weight_decay, my_lr_scale=1.0),
    ]
    for name, param in sorted(model.named_parameters()):
        group = 1 if "att.w0" in name else 2 if param.squeeze().ndim >= 2 and ".weight" in name else 0
        groups[group]["params"].append(param)
    return torch.optim.AdamW(groups, lr=config.lr_init, betas=config.betas, eps=config.eps)


def learning_rate(config, step):
    if config.warmup_updates and step <= config.warmup_updates:
        return config.lr_init * step / config.warmup_updates
    fraction = (step - config.warmup_updates - 1) / max(1, config.max_updates - config.warmup_updates - 1)
    return config.lr_final + 0.5 * (config.lr_init - config.lr_final) * (1 + math.cos(math.pi * fraction))


def update_window(model, optimizer, batches, *, config, device):
    tokens = sum(int(batch.mask.sum()) for batch in batches)
    optimizer.zero_grad(set_to_none=True)
    ce = penalty = 0.0
    for batch in batches:
        with autocast(device):
            logits = model(batch.inputs)
        terms = objective_terms(logits, batch, penalty_weight=config.logit_penalty_weight)
        ((terms.ce_sum + terms.penalty_sum) / tokens).backward()
        ce += float(terms.ce_sum.detach())
        penalty += float(terms.penalty_sum.detach())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip, error_if_nonfinite=True)
    optimizer.step()
    return dict(
        music_ce=ce / tokens, logit_penalty=penalty / tokens, grad_norm=float(norm),
        supervised_tokens=tokens, input_tokens=sum(int(b.lengths.sum()) for b in batches),
        compute_tokens=sum(b.inputs.numel() for b in batches),
    )


def evaluate(model, stream, *, config, device, stage, limit=None):
    roles = getattr(stream, "validation_roles",
                    ("development_declared", "development_fact") if stage in ("joint", "tonal") else (None,))
    result = {}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for role in roles:
                rows = stream.validation_rows(role=role) if role else stream.validation_rows()
                ce = 0.0
                tokens = samples = 0
                for ref, row in islice(rows, limit):
                    batch = collate([(ref, row)], context=config.model.context, device=device)
                    with autocast(device):
                        logits = model(batch.inputs)
                    terms = objective_terms(logits, batch, penalty_weight=0.0)
                    ce += float(terms.ce_sum)
                    tokens += terms.valid_tokens
                    samples += 1
                result[role or "validation"] = dict(
                    music_ce=ce / tokens if tokens else None, supervised_tokens=tokens, samples=samples,
                )
    finally:
        model.train(was_training)
    return result


def train_loop(config, stream, model, out, *, stage, device, source=None, resume=None,
               stop_after=None, validation_limit=None):
    validate_config(config)
    stop = config.max_updates if stop_after is None else stop_after
    if not 1 <= stop <= config.max_updates:
        raise ValueError("stop-after must be within the configured training budget")
    out = Path(out)
    optimizer = make_optimizer(model, config)
    progress = TrainingProgress()
    best_ce = None
    source_info = None
    if resume:
        state = load_checkpoint(resume)
        if state["config"] != asdict(config):
            raise ValueError("resume configuration differs; use --source for a new fine-tuning run")
        if state["identity"].get("stage", stage) != stage:
            raise ValueError("resume stage differs")
        stream.load_state_dict(state["sampler_state"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        progress = TrainingProgress(**state["progress"])
        best_ce = state["scheduler"].get("best_ce")
        source_info = state["identity"].get("source")
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    elif source:
        state = load_checkpoint(source)
        model.load_state_dict(state["model"])
        source_info = dict(checkpoint=str(Path(source).resolve()), update=state["progress"]["update"])
        del state
    if progress.update >= stop:
        raise ValueError("checkpoint already reached stop-after")
    if resume and any(int(p.stem.split("-")[1]) > progress.update for p in out.glob("update-*.pt")):
        raise ValueError("output contains later checkpoints; select a new output directory")
    out.mkdir(parents=True, exist_ok=bool(resume))
    identity = dict(stage=stage, release_id=stream.manifest["release_id"])
    if source_info:
        identity["source"] = source_info
    write(out / "config.json", asdict(config))
    metrics = out / f"metrics-{progress.update:06d}.jsonl"
    started = time.perf_counter()
    model.train()
    status = "complete"
    checkpoint = Path(resume) if resume else None

    def commit(improved=False):
        return save_checkpoint(out, dict(
            format=FORMAT, identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=dict(update=progress.update, best_ce=best_ce), progress=asdict(progress),
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else [],
            sampler_state=stream.state_dict(), config=asdict(config),
            runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda),
        ), best=improved)

    for step in range(progress.update + 1, stop + 1):
        sampler_before = stream.state_dict()
        try:
            batches = [collate(
                [stream.next_train() for _ in range(config.micro_batch)],
                context=config.model.context, device=device,
            ) for _ in range(config.accumulation)]
        except (ConditionExhausted, JointExhausted) as error:
            stream.load_state_dict(sampler_before)
            status = "sampling_exhausted"
            if progress.update:
                checkpoint = commit()
            print(canonical(dict(status=status, update=progress.update, reason=str(error))), flush=True)
            break
        lr = learning_rate(config, step)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["my_lr_scale"]
        stats = update_window(model, optimizer, batches, config=config, device=device)
        progress.update = step
        for key in ("supervised_tokens", "input_tokens", "compute_tokens"):
            setattr(progress, key, getattr(progress, key) + stats[key])
        validation = evaluate(model, stream, config=config, device=device, stage=stage, limit=validation_limit) \
            if step % config.eval_every == 0 or step == stop else None
        improved = False
        if validation:
            count = sum(v["supervised_tokens"] for v in validation.values())
            score = sum(v["music_ce"] * v["supervised_tokens"] for v in validation.values() if v["music_ce"] is not None) / count if count else None
            improved = score is not None and (best_ce is None or score < best_ce)
            if improved:
                best_ce = score
        if step % config.checkpoint_every == 0 or step == stop or improved:
            checkpoint = commit(improved)
        record = dict(update=step, lr=lr, **stats, validation=validation)
        with metrics.open("a", encoding="utf-8") as f:
            f.write(canonical(record) + "\n")
        print(canonical(record), flush=True)
    report = dict(status=status, progress=asdict(progress), checkpoint=str(checkpoint) if checkpoint else None,
                  elapsed_seconds=time.perf_counter() - started)
    if device == "cuda":
        report["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated()
    write(out / "report.json", report)
    return report
