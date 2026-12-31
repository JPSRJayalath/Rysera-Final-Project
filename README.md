# Rysera

Local document and handwriting OCR using Surya. The app extracts printed invoices into fields and opens handwriting in Writing Review.

## Start

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_desktop.py
```

On launch, Rysera checks the local cache and downloads missing model files
in parallel. This includes the Surya OCR model and vision projector, the
Surya training checkpoint, and the Qwen3 4B Instruct and two Gemma invoice
models. The first setup needs internet access and several GB of free space.
Progress and failures appear in the launch terminal. Failed downloads are
retried on the next launch.

The invoice selector also discovers instruction GGUF files in the Hugging
Face cache. Qwen3 is selected by default. Install a compatible llama.cpp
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

The output panel shows training progress. Logs are saved in `data/training_runs/` and each completed adapter gets its own directory under `data/models/`.

To use a completed adapter, set `RYSERA_SURYA_ADAPTER` to its directory before starting the app. See [SURYA_TRAINING.md](SURYA_TRAINING.md) for details.

## Self-Learning

When users correct extracted invoice fields in the Review page, the image + original OCR output + corrected fields are automatically saved as training pairs in `data/self_learning/`. Use the Admin Panel → Model Training to fine-tune Surya on your collected corrections.
# Local AI for invoice line items

The upload screen can use a local Ollama model to interpret invoice and bill
line items. Surya still performs OCR. The built-in parser is used if the local
model is unavailable or returns no items.

Install [Ollama](https://ollama.com/download) for your platform (Windows, macOS, or Linux), start its local service,
and download the default model once.

```bash
ollama pull qwen3:8b
```

Enable **Use local AI for line items** on the upload screen. The app connects
to Ollama at `127.0.0.1:11434`. To use another installed model, set
`RYSERA_INVOICE_MODEL` before starting Streamlit. Review the editable line
items before saving, especially when OCR omits prices or totals.
# Using llama.cpp instead of Ollama

Install [llama.cpp](https://github.com/ggerganov/llama.cpp/releases) for your platform (Windows, macOS, or Linux), then download a Gemma GGUF with your `llama` CLI.

```bash
llama download -hf ggml-org/gemma-3-4b-it-GGUF:Q4_K_M --no-mmproj
```

Rysera starts the selected llama model when invoice extraction needs it.
Choose the model under **Llama invoice model**. After the AI request for an
invoice completes (including all pages' OCR text), Rysera stops the server
immediately so the model process releases its memory. Download the selected model with
`llama download`. Rysera chooses an available local port for the server.
The default selection is **Qwen3 4B Instruct · UD-Q4_K_XL**, chosen for
instruction-following and structured text extraction. Gemma 4 E2B and Gemma 3
4B are also available in the model list. Download the selected model before
first use.

```bash
llama download -hf ggml-org/gemma-4-E2B-GGUF:Q8_0 --no-mmproj
```

For Qwen3 4B Instruct, download its matching quantization before selecting it:

```bash
llama download -hf unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL --no-mmproj
```

The app starts llama in offline mode. If startup fails, the line item notice
shows the server's error output. Check that the selected model is cached and
that your installed llama version supports its architecture.

Bill totals are read from labeled OCR summary fields. If no reliable total
label is found, the field is left blank for review. Saving line items does
not replace the bill total with the item sum, which may exclude tax or discounts.

Then launch Rysera from the project directory.

```bash
source .venv/bin/activate
python run_desktop.py
```

Keep **Use local AI for line items** enabled. Rysera sends OCR text to the
local server. If it is unavailable, the built-in parser is used.
Surya OCR uses the existing Surya backend and is separate from the invoice
chat model selection.
