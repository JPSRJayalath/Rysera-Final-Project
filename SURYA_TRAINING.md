# Rysera Surya setup and data

## Run

From the project directory, use the same Python environment for installation and running.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_desktop.py
```

Surya also needs an inference backend. Follow the [Surya setup instructions](https://github.com/datalab-to/surya). Enable Handwriting mode before extraction. The app automatically saves handwriting in `data/scans.db` with Pending status. Printed invoices go to `data/invoce.db`, and forms go to `data/forms.db`. Printed scans go to `data/scans.db`. The original `data/auditor.db` remains available in the legacy archive. Review opens Writing Review. Applying a transcription saves it in the same database and adds a training image and text pair to `data/self_learning/blocks/`. No save location is required.

## Data layout

- `data/invoce.db`, `data/forms.db` and `data/scans.db` contain new document sessions. Keep `data/auditor.db` for the legacy archive.
- `uploads/` contains source documents referenced by sessions.
- `data/self_learning/blocks/` contains reviewed handwriting and text blocks.
- `data/self_learning/all_invoices/` contains prepared invoice crops.
- `data/self_learning/prepared_all/` contains Tamil and receipt crops.
- `data/raw/`, `data/ground_truth/` and `data/models/hf_datasets/` contain original datasets. Keep them to regenerate crops.
- `data/models/surya_adapter/` contains the trained adapter if training has completed.

## Train using prepared data

```bash
python -m pip install -r requirements-finetune.txt
python scripts/finetune_surya.py --data data/self_learning/all_invoices data/self_learning/prepared_all data/self_learning/blocks --epochs 2 --gradient-checkpointing
```

Training can take a long time on a Mac. Checkpoints are saved under the output directory. Resume with `--resume data/models/surya_adapter/checkpoint-N` using an existing checkpoint number.

After reviewing evaluation results, enable the adapter with

```bash
export RYSERA_SURYA_ADAPTER="$PWD/data/models/surya_adapter"
python run_desktop.py
```

## Prepare again only when source data changes

```bash
python scripts/prepare_surya_invoices.py --limit 100000 --accept-ground-truth --output data/self_learning/all_invoices
python scripts/prepare_surya_hf.py --accept-ground-truth
```

The invoice converter assumes A4 PDF coordinates with bottom-left origin. Inspect sample crops before training. SROIE test data stays held out. The Sinhala corpus folder currently contains a README only. IndicCorp text needs rendered images and a font with matching script support. The optional `scripts/render_surya_text.py` requires fontTools and Pillow with libraqm.

## Optional cleanup

After backing up anything you want to retain, you may delete `data/models/akuru_crnn`, `data/models/tamil_htr`, `data/models/char_dataset` and `data/models/trained` if you no longer need legacy experiments. These are not used by Surya. Original datasets can be archived after preparation if you accept losing easy regeneration. Keep the database and uploads for saved sessions.
