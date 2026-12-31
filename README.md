# Rysera

Local document and handwriting OCR using Surya. The app extracts printed invoices into fields and opens handwriting in Writing Review.

## Start

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_desktop.py
```

On launch, Rysera checks the project models folder and downloads missing files
in parallel. This includes the Surya OCR model and vision projector, the
Surya training checkpoint, and the Qwen3 4B Instruct and two Gemma invoice
models. The first setup needs internet access and several GB of free space.
Progress and failures appear in the launch terminal. Failed downloads are
retried on the next launch.

The invoice selector also discovers GGUF files in the project models folder.
Qwen3 is selected by default. Install a compatible llama.cpp
including `llama` and `llama-server` for local inference on macOS or CPU.
For training, install `requirements-finetune.txt` as well.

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

In **Upload & Extract**, choose **Camera capture** and select **Computer camera** to enable a built-in/USB camera, **HTTP camera stream** to preview `http://127.0.0.1:8765/cam.ts`, or a phone camera option to use an Android phone. Computer-camera access is requested only after clicking **Request camera access**; if access is denied, allow it for Rysera or the Python/Terminal app in **System Settings → Privacy & Security → Camera**. The live guide turns green when the page is framed and clear, yellow when it needs refocusing/repositioning, and red when the page is not properly framed. **Auto capture** captures after a clear frame stays green briefly.

The Android option requires Android 12 or newer, USB debugging, and `scrcpy` plus `ffmpeg` installed on the computer. See [External Tools Installation](#external-tools-installation) for install commands on Windows, macOS, and Linux. Connect and authorize the phone, then click **Connect phone camera** and approve any permission prompt on the phone. **Phone Front cam (scrcpy)** selects camera ID 1; **Phone Back cam (scrcpy)** selects camera ID 0. The stream requests 1920×1080 at 15 FPS. Choose **Original** to use no orientation option, or **Rotate 90°** to pass `--orientation=90`. Camera IDs and supported resolutions vary by phone.

Training and self-learning data is stored in `data/admin/` and `data/self_learning/`.

## Training and cleanup

See [SURYA_TRAINING.md](SURYA_TRAINING.md) for prepared data, training commands, and optional legacy cleanup.

## Train from the app

Open **Training** in the navigation. Prepare Suchinthana if its source folder exists, select the prepared datasets, choose the number of epochs, and press **Start training**.

The output panel shows training progress. Logs are saved in `data/training_runs/`
and each new adapter gets its own directory under `models/surya-runs/`.

To use a completed adapter, set `RYSERA_SURYA_ADAPTER` to its directory before starting the app. See [SURYA_TRAINING.md](SURYA_TRAINING.md) for details.

## Self-Learning

When users correct extracted invoice fields in the Review page, the image + original OCR output + corrected fields are automatically saved as training pairs in `data/self_learning/`. Use the Admin Panel → Model Training to fine-tune Surya on your collected corrections.
# Local models

On launch Rysera prepares the project folder:

~~~text
models/
  qwen3/model.gguf
  gemma4/model.gguf
  gemma3/model.gguf
  surya-ocr/surya-2.5.gguf
  surya-ocr/surya-2.5-mmproj.gguf
  surya-training/
~~~

The training folder contains the Transformers checkpoint files. Rysera copies
known models from the Hugging Face cache when available and downloads missing
files into the project folder. Existing project files are reused. Model files
are excluded from Git.

The invoice selector discovers additional single-file GGUF models placed in
the models directory. Keep Surya and vision projector files in their designated
folders. Restart Rysera after adding a model. Qwen3 is selected by default.

Install llama.cpp with llama and llama-server on your PATH for local inference.
Install requirements-finetune.txt for Surya training. First setup needs internet
access and several GB of free disk space.

## Find existing model files

From the project directory, list project model files:

~~~bash
find ./models -type f -print
~~~

On macOS, the usual Hugging Face cache is:

~~~text
/Users/samithu/.cache/huggingface/hub
~~~

List cached GGUF files with:

~~~bash
find "$HOME/.cache/huggingface/hub" -name '*.gguf' -print
~~~

The launch terminal prints the project path for each prepared model. A custom
HF_HOME or HF_HUB_CACHE setting can change the cache location. The Python
package exposes the configured cache path:

~~~bash
python -c 'from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)'
~~~

Enable Use local AI for line items to run the selected invoice model. Rysera
starts llama with the project file path and stops it after extraction. Bill
totals are read from OCR summary fields. Review the extracted values before saving.
