"""Fine-tune a Surya block recognition LoRA on reviewed image transcriptions.

Install requirements-finetune.txt and run from the project root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.surya_finetune import BASE_MODEL, encode_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", default=[Path("data/self_learning/blocks")])
    parser.add_argument("--output", type=Path, default=Path("data/models/surya_adapter"))
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Reduce memory use at the cost of additional computation")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from a Trainer checkpoint directory")
    parser.add_argument("--max-image-side", type=int, default=768,
                        help="Resize large images before encoding")
    parser.add_argument("--max-text-chars", type=int, default=400,
                        help="Skip longer transcriptions; 0 disables filtering")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    args = parser.parse_args()
    if args.max_image_side < 28 or args.max_text_chars < 0:
        parser.error("Use an image side of at least 28 and a nonnegative text limit.")

    records = []
    for root in args.data:
        for path in sorted(root.rglob("*.json")):
            item = json.loads(path.read_text(encoding="utf-8"))
            if item.get("reviewed") and item.get("text") and item.get("image") and (path.parent / item["image"]).is_file():
                item["_root"] = str(path.parent)
                records.append(item)
    if args.max_text_chars:
        before = len(records)
        records = [r for r in records if len(r["text"]) <= args.max_text_chars]
        print(f"Skipped {before - len(records)} long transcriptions")
    available = [r for r in records if r.get("split") not in {"test", "validation"}]
    groups = {r["document_id"] for r in available}
    if len(groups) < 2:
        parser.error("At least two distinct training source groups are needed.")
    ranked = sorted(groups, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
    validation_groups = set(ranked[:max(1, len(ranked) // 5)])
    train = [r for r in available if r["document_id"] not in validation_groups]
    validation = [r for r in available if r["document_id"] in validation_groups]
    validation.extend(r for r in records if r.get("split") == "validation")
    test = [r for r in records if r.get("split") == "test"]
    print(f"Training blocks {len(train)}, validation blocks {len(validation)}, held out test blocks {len(test)}")

    from PIL import Image
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

    processor = AutoProcessor.from_pretrained(args.base_model)
    mps = torch.backends.mps.is_available() and not torch.cuda.is_available()
    dtype = args.dtype
    if dtype == "auto":
        dtype = "float16" if mps else ("bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float32")
    model = AutoModelForImageTextToText.from_pretrained(args.base_model, dtype=getattr(torch, dtype))
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False

    def collate(items):
        # One image per batch keeps visual token lengths and masks aligned.
        item = items[0]
        with Image.open(Path(item["_root"]) / item["image"]) as image:
            image = image.convert("RGB")
            image.thumbnail((args.max_image_side, args.max_image_side), Image.Resampling.LANCZOS)
            return encode_example(processor, image, item["text"])

    class SparseLossTrainer(Trainer):
        """Project only positions that predict supervised answer tokens."""
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            import torch.nn.functional as F
            labels = inputs.pop("labels")
            # The collator uses one image per batch. Position t predicts token t+1.
            positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=False).flatten()
            targets = labels[0, 1:].index_select(0, positions)
            outputs = model(**inputs, logits_to_keep=positions)
            loss = F.cross_entropy(outputs.logits[0].float(), targets)
            return (loss, outputs) if return_outputs else loss

    settings = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=args.learning_rate,
        eval_strategy="epoch", save_strategy="steps", save_steps=500,
        save_total_limit=2, logging_steps=10,
        dataloader_pin_memory=torch.cuda.is_available(),
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, report_to="none",
    )
    trainer = SparseLossTrainer(model=model, args=settings, train_dataset=train,
                      eval_dataset=validation, data_collator=collate)
    trainer.train(resume_from_checkpoint=args.resume)
    metrics = trainer.evaluate()
    if test:
        metrics.update(trainer.evaluate(eval_dataset=test, metric_key_prefix="test"))
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    (args.output / "evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved adapter to {args.output}. Validation metrics: {metrics}")


if __name__ == "__main__":
    main()
