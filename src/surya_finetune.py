"""Optional local adapter inference and shared supervised training formatting."""
from __future__ import annotations

from html import escape
import os
from pathlib import Path

LOCAL_BASE = Path(__file__).resolve().parents[1] / "models" / "surya-training"
BASE_MODEL = os.environ.get("RYSERA_SURYA_BASE_MODEL") or (
    str(LOCAL_BASE) if (LOCAL_BASE / "config.json").is_file() else "datalab-to/surya-ocr-2.5"
)
BLOCK_PROMPT = "OCR this block image to HTML."


def encode_example(processor, image, text=None):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": BLOCK_PROMPT},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix = processor(text=[prompt], images=[image], return_tensors="pt")
    if text is None:
        return prefix
    answer = "<p>" + escape(text).replace("\n", "<br>") + "</p>"
    ending = processor.tokenizer.eos_token or ""
    batch = processor(text=[prompt + answer + ending], images=[image], return_tensors="pt")
    labels = batch["input_ids"].clone()
    labels[:, :prefix["input_ids"].shape[1]] = -100
    batch["labels"] = labels
    return batch


class LocalBlockAdapter:
    def __init__(self, adapter_path, base_model=None):
        self.adapter_path = adapter_path
        self.base_model = base_model
        self.model = None
        self.processor = None

    def _load(self):
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.base_model = self.base_model or (
            BASE_MODEL if (LOCAL_BASE / "config.json").is_file()
            else PeftConfig.from_pretrained(self.adapter_path).base_model_name_or_path
        )
        self.processor = AutoProcessor.from_pretrained(self.base_model)
        base = AutoModelForImageTextToText.from_pretrained(self.base_model)
        self.model = PeftModel.from_pretrained(base, self.adapter_path).to(self.device).eval()

    def recognize(self, image):
        import torch
        if self.model is None:
            self._load()
        batch = encode_example(self.processor, image).to(self.device)
        with torch.inference_mode():
            ids = self.model.generate(**batch, max_new_tokens=2048, do_sample=False)
        generated = ids[:, batch["input_ids"].shape[1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]
