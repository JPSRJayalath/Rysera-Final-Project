# Rysera

Local document and handwriting OCR using Surya. The app extracts printed invoices into fields and opens handwriting in Writing Review.

## Start

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_desktop.py
```

Install a compatible Surya inference backend using the [Surya setup guide](https://github.com/datalab-to/surya).

Documents are saved automatically according to their type.

- Invoices go to `data/invoce.db`.
- Forms go to `data/forms.db`.
- Printed scans and handwriting go to `data/scans.db`.

Handwriting mode always uses Scans. Apply a writing review to save the corrected text and add a training example. Use Document archive to browse each database. The original `data/auditor.db` remains available as the legacy archive.

## Training and cleanup

See [SURYA_TRAINING.md](SURYA_TRAINING.md) for prepared data, training commands, and optional legacy cleanup.
