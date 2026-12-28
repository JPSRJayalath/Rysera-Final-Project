# Rysera

Local document and handwriting OCR using Surya. The app extracts printed invoices into fields and opens handwriting in Writing Review.

## Start

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_desktop.py
```

Admin Panel training output is shown live in **Model Training** and in the
terminal used to launch the app. It is also saved to `streamlit_desktop.log`
and the individual training logs under `data/training_runs/`.
Dataset import and preparation command output is shown live in **Dataset Manager**.

Install a compatible Surya inference backend using the [Surya setup guide](https://github.com/datalab-to/surya).

Documents are saved automatically according to their type.

- Multi-page PDF uploads are supported. The upload preview shows page 1, OCR processes all pages, and review lets you switch pages to see the matching OCR text, source image, and text blocks.
- Invoices go to `data/invoce.db`.
- Forms go to `data/forms.db`.
- Printed scans and handwriting go to `data/scans.db`.

Handwriting mode always uses Scans. Apply a writing review to save the corrected text and add a training example. Use Document archive to browse each database. The original `data/auditor.db` remains available as the legacy archive.

## Authentication & Admin

The app now requires login. On first launch, create an admin account. The desktop app clears the saved login session at startup and when its window closes, so reopening it requires logging in again. The admin panel provides:

- **Dashboard** - Overview of users and training jobs
- **Dataset Manager** - Create and manage dataset folders, upload training images
- **Model Training** - Create and run Surya OCR training jobs
- **User Management** - View and manage registered users
- **Change Password** - Change your account password
- **Terminal** - Built-in terminal for admin commands

In **Upload & Extract**, choose **Camera capture** and select **Computer camera** to enable a built-in/USB camera, or choose a phone camera option to use an Android phone. Computer-camera access is requested only after clicking **Request camera access**; if access is denied, allow it for Rysera or the Python/Terminal app in **System Settings → Privacy & Security → Camera**. The live guide turns green when the page is framed and clear, yellow when it needs refocusing/repositioning, and red when the page is not properly framed. **Auto capture** captures after a clear frame stays green briefly.

The Android option requires Android 12 or newer, USB debugging, and `scrcpy` plus `ffmpeg` installed on the computer (macOS: `brew install scrcpy ffmpeg`). Connect and authorize the phone, then click **Connect phone camera** and approve any permission prompt on the phone. **Phone Front cam (scrcpy)** selects camera ID 1; **Phone Back cam (scrcpy)** selects camera ID 0. The stream requests 1920×1080 at 15 FPS. Choose **Original** to use no orientation option, or **Rotate 90°** to pass `--orientation=90`. Camera IDs and supported resolutions vary by phone.

Training and self-learning data is stored in `data/admin/` and `data/self_learning/`.

## Training and cleanup

See [SURYA_TRAINING.md](SURYA_TRAINING.md) for prepared data, training commands, and optional legacy cleanup.

## Train from the app

Open **Training** in the navigation. Prepare Suchinthana if its source folder exists, select the prepared datasets, choose the number of epochs, and press **Start training**.

The output panel shows training progress. Logs are saved in `data/training_runs/` and each completed adapter gets its own directory under `data/models/`.

To use a completed adapter, set `RYSERA_SURYA_ADAPTER` to its directory before starting the app. See [SURYA_TRAINING.md](SURYA_TRAINING.md) for details.

## Self-Learning

When users correct extracted invoice fields in the Review page, the image + original OCR output + corrected fields are automatically saved as training pairs in `data/self_learning/`. Use the Admin Panel → Model Training to fine-tune Surya on your collected corrections.
