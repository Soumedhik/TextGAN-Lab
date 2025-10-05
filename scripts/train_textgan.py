"""Example training entry point for TextGAN Lab components.

This script wires together the reusable modules defined in the `textgan_lab`
package and demonstrates how to structure a training loop that benefits from
adaptive schedulers, enhanced feedback, semi-supervised fine-tuning, and modern
evaluation metrics.

The implementation intentionally keeps the heavy-lifting parts (model
architectures, data loading) lightweight and replaceable so you can plug in
project-specific logic. Run with `--dry-run` to execute a minimal synthetic
loop that exercises the plumbing without long downloads or GPU usage.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from textgan_lab import (
    AdaptiveGANScheduler,
    CosineWarmupScheduler,
    EnhancedFeedbackMechanism,
    ModelCheckpointer,
    SemiSupervisedTrainer,
    WGANLoss,
    calculate_self_bleu,
)

# Optional heavy imports are deferred until needed to keep the dry run fast.
transformers = None


@dataclass
class TrainingConfig:
    """Configuration container for the example training pipeline."""

    model_name: str = "sshleifer/tiny-gpt2"
    batch_size: int = 4
    seq_len: int = 32
    lr_generator: float = 5e-5
    lr_discriminator: float = 1e-4
    max_steps: int = 20
    warmup_steps: int = 5
    checkpoint_dir: str = "artifacts/checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dry_run: bool = False


class SyntheticTextDataset(Dataset):
    """Minimal dataset that creates token-like tensors on the fly."""

    def __init__(self, vocab_size: int, seq_len: int, items: int) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.items = items

    def __len__(self) -> int:  # pragma: no cover - trivial
        return self.items

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:  # pragma: no cover - trivial
        torch.manual_seed(idx)
        tokens = torch.randint(0, self.vocab_size, (self.seq_len,), dtype=torch.long)
        return {
            "input_ids": tokens,
            "attention_mask": torch.ones_like(tokens),
            "labels": tokens.clone(),
        }


def build_tokenizer_and_model(model_name: str) -> Tuple[Any, Any]:
    """Lazily import transformers and load a causal LM model and tokenizer."""

    global transformers
    if transformers is None:  # pragma: no cover - import guard
        import transformers as _transformers

        transformers = _transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name)
    return tokenizer, model


class SimpleDiscriminator(nn.Module):
    """Tiny discriminator that mimics a regression-style human-ness scorer."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Average pool over the sequence dimension (expects padding already zeroed).
        features = inputs.mean(dim=1)
        return self.model(features)


def prepare_optimizers(
    generator: nn.Module,
    discriminator: nn.Module,
    config: TrainingConfig,
) -> Tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    gen_opt = AdamW(generator.parameters(), lr=config.lr_generator)
    disc_opt = AdamW(discriminator.parameters(), lr=config.lr_discriminator)
    return gen_opt, disc_opt


def run_training_loop(config: TrainingConfig) -> None:
    """Execute a minimal yet fully-wired GAN training loop."""

    tokenizer, generator = build_tokenizer_and_model(config.model_name)
    generator.to(config.device)
    discriminator = SimpleDiscriminator(generator.config.n_embd).to(config.device)

    dataloader: Iterable[Dict[str, torch.Tensor]]
    if config.dry_run:
        dataset = SyntheticTextDataset(vocab_size=tokenizer.vocab_size, seq_len=config.seq_len, items=16)
        dataloader = DataLoader(dataset, batch_size=config.batch_size)
    else:  # pragma: no cover - requires project-specific data
        raise NotImplementedError(
            "Replace the dry-run dataset with your project-specific dataloader"
        )

    gen_opt, disc_opt = prepare_optimizers(generator, discriminator, config)

    # Learning rate schedulers.
    gen_scheduler = CosineWarmupScheduler(
        gen_opt,
        warmup_steps=config.warmup_steps,
        total_steps=config.max_steps,
        min_lr=1e-7,
    )
    disc_scheduler = CosineWarmupScheduler(
        disc_opt,
        warmup_steps=config.warmup_steps,
        total_steps=config.max_steps,
        min_lr=1e-7,
    )
    adaptive_scheduler = AdaptiveGANScheduler(
        generator_optimizer=gen_opt,
        discriminator_optimizer=disc_opt,
    )

    feedback = EnhancedFeedbackMechanism()
    wgan_loss = WGANLoss(lambda_gp=5.0)
    checkpointer = ModelCheckpointer(checkpoint_dir=config.checkpoint_dir, save_interval=5, verbose=False)

    generator.train()
    discriminator.train()

    for step, batch in enumerate(dataloader, start=1):
        if step > config.max_steps:
            break

        batch = {k: v.to(config.device) for k, v in batch.items()}

        # Generator forward pass with LM loss.
        outputs = generator(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        lm_loss = outputs.loss

        # Build embeddings for discriminator training.
        embedding_layer = generator.get_input_embeddings()
        real_sequences = embedding_layer(batch["input_ids"]).detach()
        real_sequences = real_sequences * batch["attention_mask"].unsqueeze(-1).float()

        # Enhanced feedback for generator (also returns differentiable soft embeddings).
        human_score, soft_embeddings = feedback.get_discriminator_feedback(
            logits=outputs.logits,
            embedding_matrix=embedding_layer.weight,
            discriminator_forward_fn=lambda emb, mask=None: discriminator(
                emb * (mask.unsqueeze(-1).float() if mask is not None else 1.0)
            ),
            attention_mask=batch["attention_mask"],
        )

        fake_sequences = soft_embeddings.detach() * batch["attention_mask"].unsqueeze(-1).float()

        # Discriminator update with Wasserstein loss and gradient penalty.
        disc_opt.zero_grad()
        d_loss, *_ = wgan_loss.discriminator_loss(
            discriminator=lambda samples, *_: discriminator(samples),
            real_samples=real_sequences,
            fake_samples=fake_sequences,
            real_masks=batch["attention_mask"],
            fake_masks=batch["attention_mask"],
            device=config.device,
        )
        d_loss.backward()
        disc_opt.step()
        disc_scheduler.step()

        diversity_penalty = feedback.calculate_diversity_penalty(
            generated_texts=batch["input_ids"].tolist(),
            tokenizer=tokenizer,
            device=config.device,
        )

        gen_opt.zero_grad()
        combined_loss, *_ = feedback.calculate_generator_loss(
            lm_loss=lm_loss,
            human_score=human_score,
            diversity_penalty=diversity_penalty,
        )
        combined_loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
        gen_opt.step()
        gen_scheduler.step()

        adaptive_scheduler.update(gen_loss=combined_loss.item(), disc_loss=d_loss.item())

        if step % 5 == 0:
            sample_texts = tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
            self_bleu = calculate_self_bleu(sample_texts, sample_size=4)
            metrics = {
                "step": step,
                "generator_loss": combined_loss.item(),
                "discriminator_loss": d_loss.item(),
                "self_bleu_4": self_bleu["self_bleu_4"],
            }
            should_stop, is_best = checkpointer.update_metrics(step, metrics)
            checkpointer.save_checkpoint(
                epoch=step,
                generator=generator,
                discriminator=discriminator,
                generator_optimizer=gen_opt,
                discriminator_optimizer=disc_opt,
                generator_scheduler=gen_scheduler,
                discriminator_scheduler=disc_scheduler,
                metrics=metrics,
                is_best=is_best,
            )
            if should_stop:
                break

    checkpointer.save_training_history()


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train a TextGAN with advanced components.")
    parser.add_argument("--dry-run", action="store_true", help="Run a quick synthetic training loop.")
    parser.add_argument("--output-config", type=Path, help="Optional path to dump the resolved config.")
    args = parser.parse_args()
    config = TrainingConfig(dry_run=args.dry_run)
    if args.output_config:
        args.output_config.parent.mkdir(parents=True, exist_ok=True)
        args.output_config.write_text(json.dumps(asdict(config), indent=2))
    return config


def main() -> None:  # pragma: no cover - entry point
    config = parse_args()
    run_training_loop(config)


if __name__ == "__main__":  # pragma: no cover - script execution
    main()
