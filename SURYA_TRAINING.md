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
- `models/surya-runs/` contains trained adapters. Older runs may also remain under `data/models/`.

## Train using prepared data

From the project root, activate the project environment and install training dependencies.

```bash
source .venv/bin/activate
python -m pip install -r requirements-finetune.txt
```

### Import a dataset ZIP in the Admin Panel

Open **Admin Panel → Dataset Manager** and upload a ZIP. The app checks for reviewed JSON sidecars containing `image`, `text` and `document_id`, with the referenced image present. Matching archives are extracted under `data/self_learning/` and become available in Model Training. A training run still needs enough distinct document groups to create both training and validation data. Other archives are extracted under `data/raw/` as source data; compatible Parquet or Suchinthana layouts are also prepared automatically, while unknown formats need labels or conversion before training. Existing folders are not overwritten.

### Load datasets from a folder

Place ZIP archives, `.parquet` shards, or dataset folders in `data/importDatasets/`, then select **Load and import datasets** in **Admin Panel → Dataset Manager**. Reviewed image/text folders are copied under `data/self_learning/`. Compatible Parquet files with `image` and `text` columns are converted with `scripts/prepare_surya_parquet.py`; shard filenames containing `test`, `valid`, or `validation` retain those splits. A folder with a Suchinthana CSV (`Filename` and `Text` columns) and matching images under `out/` is prepared directly under `data/self_learning/`. Other folders are preserved under `data/raw/` for later preparation. After a successful import, its source files are removed from `data/importDatasets/`; failed imports remain there so they can be retried.

Import and preparation commands stream their progress into the Dataset Manager status panel.

### Use the app

Run `python run_desktop.py`, open Model training, select prepared datasets and an epoch count, then choose a starting model. Choose the existing adapter to continue learning from its weights. Base Surya starts a new adapter. Select Start training and follow the output in the app.

### Use the command line

Start a fresh adapter with the prepared Sinhala, invoice, Tamil and reviewed block folders you want to include.

```bash
python scripts/finetune_surya.py --data data/self_learning/sinhala data/self_learning/sinhala_suchinthana data/self_learning/all_invoices data/self_learning/prepared_all data/self_learning/blocks --epochs 2 --gradient-checkpointing
```

To continue from the existing adapter, add `--init-adapter` and choose a new output directory.

```bash
python scripts/finetune_surya.py --data data/self_learning/sinhala_suchinthana data/self_learning/blocks --init-adapter data/models/surya_adapter --output data/models/surya_sinhala_v2 --epochs 2 --gradient-checkpointing
```

Training can take a long time on a Mac. The script uses MPS when available, CUDA when available, or CPU. Without `--output`, a timestamped directory is created under `models/surya-runs/`. App runs save there too, with logs in `data/training_runs/`. To resume an interrupted Trainer run, use `--resume models/surya-runs/RUN/checkpoint-N --output models/surya-runs/RUN` with the same data and training settings. Use a checkpoint that actually exists.

The trainer reads JSON metadata alongside images. Each record needs `image`, `text`, `document_id` and `reviewed: true`. Optional `split` values are `train`, `validation` and `test`. Source groups are kept out of training when held out for evaluation. Raw images, CSV and Parquet files alone are not training records.

After reviewing evaluation results, enable the adapter with

```bash
export RYSERA_SURYA_ADAPTER="$PWD/data/models/surya_sinhala_v2"
python run_desktop.py
```

Replace the path with the adapter directory from your run. This adapter is used for block recognition when the app starts with that environment variable set.

## Prepare again only when source data changes

```bash
python scripts/prepare_surya_invoices.py --limit 100000 --accept-ground-truth --output data/self_learning/all_invoices
python scripts/prepare_surya_hf.py --accept-ground-truth
```

For a Suchinthana-format CSV and image source, run `python scripts/prepare_suchinthana.py --source path/to/source`. Its output is `data/self_learning/sinhala_suchinthana`. Existing prepared folders do not need to be prepared again.

The invoice converter assumes A4 PDF coordinates with bottom-left origin. Inspect sample crops before training. SROIE test data stays held out. IndicCorp text needs rendered images and a font with matching script support. The optional `scripts/render_surya_text.py` requires fontTools and Pillow with libraqm.

## Optional cleanup

After backing up anything you want to retain, you may delete `data/models/akuru_crnn`, `data/models/tamil_htr`, `data/models/char_dataset` and `data/models/trained` if you no longer need legacy experiments. These are not used by Surya. Original datasets can be archived after preparation if you accept losing easy regeneration. Keep the database and uploads for saved sessions.
