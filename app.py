"""Intelligent Form & Invoice Auditor — Streamlit entry point (localhost mode).

Run:  streamlit run app.py
Then open:  http://localhost:8501
"""

from __future__ import annotations

import hashlib
import base64
import json
import os
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import cv2
import requests
import streamlit as st
import streamlit.components.v1 as components

# Also prepare models when starting directly with Streamlit.
if os.environ.get("RYSERA_MODELS_PREPARED") != "1":
    from src.model_setup import prepare_models

    @st.cache_resource
    def prepare_local_models():
        prepare_models()
        return True

    with st.spinner("Checking and downloading local models. First setup can take a while..."):
        prepare_local_models()

# Local modules
from src.capture import (
    UPLOAD_DIR,
    deskew,
    enhance_image,
    ensure_upload_dir,
    load_image,
    resize_for_display,
    load_document_pages,
    save_uploaded_file,
    to_pil,
)
from src.database import (
    count_sessions,
    create_session,
    delete_session,
    get_line_items,
    get_session,
    init_db,
    list_sessions,
    save_fields,
    save_handwriting_detection,
    set_status,
    update_field,
)
from src.export import to_csv, to_excel, to_json
from src.extract import (
    FIELD_KEYS,
    OCREngine,
    extract_pages,
    parse_fields_from_text,
)
from src.invoice_understanding import parse_invoice_document
from src.invoice_line_ai import extract_invoice_data, ground_items, item_quality
from src.llama_runtime import DEFAULT_LLAMA_MODEL, LLAMA_MODELS, MODEL_LABELS
from src.validate import run_all_validations
from src.datasets import dataset_manager, SUPPORTED_EXTENSIONS
from src.status import get_all_status, summary
from src.training_jobs import TrainingJobs, available_datasets, RUNS
from src.self_learning import (
    save_training_pair, get_training_count, train_self_learning, save_reviewed_block,
)
from src.qr_barcode import barcode_candidate_from_text, detect_qr_barcode
from src.auth import (
    authenticate,
    clear_session,
    get_current_user,
    init_admin,
    is_admin,
    register_user,
    save_session,
)
from src.admin_pages import render_admin_page, render_admin_login
from src.camera_component import camera_input
from src.camera_quality import assess_document_frame, draw_document_guide, encode_jpeg
from src.camera_preview import PREVIEW_SIZES, preview_width, rotate_preview
from src.http_camera import DEFAULT_HTTP_CAMERA_URL, HttpCameraStream
from src.scrcpy_camera import ScrcpyCamera
from src.ui_components import button_selector
from src.database import save_line_items, get_line_items

# Initialize auth system on startup
init_admin()

# ---------------------------------------------------------------------------
# Hardware acceleration (MPS on Apple Silicon M3)
# ---------------------------------------------------------------------------

def mps_status() -> dict[str, bool]:
    """Return whether PyTorch MPS (Apple Silicon GPU) is built and available."""
    try:
        import torch  # type: ignore

        return {
            "built": bool(torch.backends.mps.is_built()),
            "available": bool(torch.backends.mps.is_available()),
        }
    except Exception:
        return {"built": False, "available": False}


def create_ocr_engine(handwriting: bool = False) -> OCREngine:
    """Create a Surya OCR engine in the selected document mode."""
    return OCREngine(handwriting=handwriting)


# ---------------------------------------------------------------------------
# Page & DB setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Rysera — Form & Invoice Auditor",
    page_icon="🧾",
    layout="wide",
)

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_FILES = {
    "Invoices": DATA_DIR / "invoce.db",
    "Forms": DATA_DIR / "forms.db",
    "Scans": DATA_DIR / "scans.db",
    "Bills": DATA_DIR / "bills.db",
}
for path in DB_FILES.values():
    init_db(path)


def current_db():
    return DB_FILES[st.session_state.get("ocr_document_type", "Invoices")]


def save_text_document(sid, text, db_path):
    if get_session(sid, db_path=db_path) is None:
        create_session(sid, st.session_state.get("ocr_filename") or "document",
                       st.session_state.get("ocr_file_path") or "", db_path=db_path)
    save_fields(sid, {"notes": text}, db_path=db_path)


if "handwriting_mode" not in st.session_state:
    st.session_state.handwriting_mode = False
if "ocr" not in st.session_state:
    st.session_state.ocr = create_ocr_engine(
        st.session_state.handwriting_mode,
    )

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None
if "extracted_fields" not in st.session_state:
    st.session_state.extracted_fields = {}
if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = ""
if "validation_issues" not in st.session_state:
    st.session_state.validation_issues = []
if "file_path" not in st.session_state:
    st.session_state.file_path = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "line_items" not in st.session_state:
    st.session_state.line_items = []

# ---------------------------------------------------------------------------
# Reviewed feedback is saved from the review screen.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def new_session_id() -> str:
    return f"INV-{uuid.uuid4().hex[:8].upper()}"


def reset_extraction_state() -> None:
    st.session_state.current_session_id = None
    st.session_state.extracted_fields = {}
    st.session_state.extracted_text = ""
    st.session_state.validation_issues = []
    st.session_state.file_path = None
    st.session_state.filename = None
    for key in ("reviewed_writing", "reviewed_page_texts", "ocr_page_texts", "ocr_run_handwriting", "ocr_file_path", "ocr_filename", "ocr_run_id", "ocr_blocks", "ocr_image", "ocr_page_images", "original_fields", "fields_reviewed", "block_reviewed", "review_block_index", "document_digest", "prepared_image", "prepared_ocr_source", "prepared_image_digest", "prepared_auto_enhance"):
        st.session_state.pop(key, None)


def save_current_extraction(auto_saved: bool = False) -> str:
    """Persist the currently extracted/corrected fields to SQLite.

    Reviewed training examples can be saved separately in the review panel.
    """
    session_id = st.session_state.current_session_id or new_session_id()
    is_cached = 1 if auto_saved else 0
    if get_session(session_id, db_path=current_db()) is None:
        create_session(
            session_id=session_id,
            filename=st.session_state.get("ocr_filename") or st.session_state.filename or "unknown",
            file_path=st.session_state.get("ocr_file_path") or st.session_state.file_path or "",
            db_path=current_db(),
            is_cached=is_cached,
        )
    save_fields(
        session_id=session_id,
        fields=st.session_state.extracted_fields,
        confidences={k: 0.0 for k in st.session_state.extracted_fields},
        db_path=current_db(),
    )
    for issue in st.session_state.validation_issues:
        if issue.severity == "error":
            set_status(session_id, "Pending", db_path=current_db())
            break
    else:
        set_status(session_id, "Verified", db_path=current_db())
    st.session_state.current_session_id = session_id


    return session_id


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------

def render_header() -> None:
    title, help_col = st.columns([5, 1], vertical_alignment="center")
    with title:
        st.title("Rysera")
        st.caption("Document capture, review and local storage")
    with help_col:
        if st.button("Help", width="stretch"):
            st.session_state.help_open = True


def _prepare_image_data(img_bgr, auto_enhance: bool):
    """Prepare one page for OCR without rendering it in the UI."""
    if auto_enhance:
        img_bgr = deskew(img_bgr)
    ocr_source = img_bgr
    if auto_enhance and not st.session_state.handwriting_mode:
        img_bgr = enhance_image(img_bgr)
    return img_bgr, ocr_source


def _prepare_image_for_ocr(img_bgr, auto_enhance: bool):
    """Enhance + display an image for extraction."""
    try:
        img_bgr, ocr_source = _prepare_image_data(img_bgr, auto_enhance)
        st.session_state.prepared_ocr_source = ocr_source
        st.session_state.prepared_image = img_bgr
        st.image(to_pil(img_bgr), caption="Prepared capture", width="stretch")
        return img_bgr
    except Exception as exc:  # pragma: no cover
        st.error(f"Failed to prepare image: {exc}")
        return None


def _display_staged_image(source_digest: str, auto_enhance: bool) -> None:
    """Prepare an image only when its content or enhancement option changes."""
    prepared = st.session_state.get("prepared_image")
    is_current = (
        st.session_state.get("prepared_image_digest") == source_digest
        and st.session_state.get("prepared_handwriting") == st.session_state.handwriting_mode
        and st.session_state.get("prepared_auto_enhance") == auto_enhance
        and prepared is not None
    )
    if not is_current:
        st.session_state.prepared_image = None
        try:
            prepared = _prepare_image_for_ocr(
                load_image(st.session_state.file_path), auto_enhance
            )
        except Exception as exc:  # pragma: no cover
            st.error(f"Failed to prepare image: {exc}")
            return
        if prepared is None:
            return
        st.session_state.prepared_image_digest = source_digest
        st.session_state.prepared_auto_enhance = auto_enhance
        st.session_state.prepared_handwriting = st.session_state.handwriting_mode
    else:
        st.image(
            to_pil(prepared),
            caption="Prepared capture",
            width="stretch",
        )
    if Path(st.session_state.file_path).suffix.lower() == ".pdf":
        st.caption("Previewing page 1. OCR will process every page in this PDF.")


def _stage_camera_capture(
    image_bytes: bytes,
    camera_label: str,
    auto_enhance: bool,
) -> None:
    """Save a camera capture and prepare it for OCR."""
    source_digest = hashlib.sha256(image_bytes).hexdigest()
    if (
        st.session_state.get("document_digest") != source_digest
        or not st.session_state.file_path
    ):
        ensure_upload_dir()
        cam_name = f"capture_{uuid.uuid4().hex[:8]}.jpg"
        cam_path = str(UPLOAD_DIR / cam_name)
        with open(cam_path, "wb") as capture_file:
            capture_file.write(image_bytes)
        st.session_state.camera_name = cam_name
        st.session_state.camera_path = cam_path
        st.session_state.file_path = cam_path
        st.session_state.document_digest = source_digest
        st.session_state.prepared_image_digest = None
        st.session_state.prepared_image = None
    st.session_state.filename = Path(st.session_state.file_path).name
    st.caption(f"Camera: {camera_label}")
    _display_staged_image(source_digest, auto_enhance)


def _stop_phone_camera() -> None:
    camera = st.session_state.pop("scrcpy_camera", None)
    st.session_state.pop("_phone_clear_since", None)
    st.session_state.pop("_phone_pending_frame", None)
    if camera is not None:
        camera.stop()


def _stop_http_camera() -> None:
    camera = st.session_state.pop("http_camera", None)
    st.session_state.pop("_http_clear_since", None)
    st.session_state.pop("_http_pending_frame", None)
    if camera is not None:
        camera.stop()


def _finish_stream_capture(
    camera: ScrcpyCamera | HttpCameraStream,
    frame: np.ndarray,
) -> None:
    st.session_state["_stream_camera_capture"] = {
        "image": encode_jpeg(frame),
        "label": camera.camera_label,
    }
    if st.session_state.get("scrcpy_camera") is camera:
        _stop_phone_camera()
    elif st.session_state.get("http_camera") is camera:
        _stop_http_camera()
    else:
        camera.stop()
    st.rerun(scope="app")


def _scroll_to_stream_camera_preview(key_prefix: str) -> None:
    preview_class = f"st-key-{key_prefix}-camera-preview"
    components.html(
        f"""
        <script>
          const preview = window.parent.document.querySelector(".{preview_class}");
          if (preview) preview.scrollIntoView({{ behavior: "smooth", block: "center" }});
        </script>
        """,
        height=0,
    )


@st.fragment(run_every=0.25)
def _render_stream_camera_preview(
    camera: ScrcpyCamera | HttpCameraStream,
    auto_capture: bool,
    key_prefix: str,
) -> None:
    size = st.select_slider(
        "Preview size", options=list(PREVIEW_SIZES), value="Medium",
        key=f"{key_prefix}_preview_size",
    )
    rotation_key = f"{key_prefix}_preview_rotation"
    st.session_state.setdefault(rotation_key, 0)
    rotate_column, rotation_label = st.columns([1, 2])
    with rotate_column:
        if st.button("↺ Rotate 90° left", key=f"{key_prefix}_rotate"):
            st.session_state[rotation_key] = (st.session_state[rotation_key] - 90) % 360
    with rotation_label:
        st.caption(f"Rotation: {(-st.session_state[rotation_key]) % 360}° counterclockwise")
    frame = camera.latest_frame()
    if frame is None:
        if camera.is_running:
            waiting_message = f"Waiting for {camera.camera_label}."
            if isinstance(camera, ScrcpyCamera):
                waiting_message += " Approve any camera prompt on your phone."
            st.info(waiting_message)
        else:
            st.error(camera.error_message)
        return

    frame = rotate_preview(frame, st.session_state[rotation_key])
    pending_key = f"_{key_prefix}_pending_frame"
    clear_key = f"_{key_prefix}_clear_since"
    pending = st.session_state.get(pending_key)
    assessment = assess_document_frame(frame)
    if pending is None:
        now = time.monotonic()
        if auto_capture and assessment.color == "green":
            clear_since = st.session_state.setdefault(clear_key, now)
            if now - clear_since >= 1.2:
                pending = frame.copy()
                st.session_state[pending_key] = pending
                st.session_state.pop(clear_key, None)
        else:
            st.session_state.pop(clear_key, None)

    if pending is None:
        if st.button("📷 Capture photo", key=f"{key_prefix}_capture_photo"):
            pending = frame.copy()
            st.session_state[pending_key] = pending
            st.session_state.pop(clear_key, None)
    else:
        use_column, retake_column = st.columns(2)
        with use_column:
            if st.button("✅ Use this image", key=f"{key_prefix}_use_photo", type="primary"):
                _finish_stream_capture(camera, pending)
        with retake_column:
            if st.button("🔄 Retake", key=f"{key_prefix}_retake_photo"):
                st.session_state.pop(pending_key, None)
                st.session_state.pop(clear_key, None)
                pending = None

    if pending is not None:
        st.caption("Captured photo · Review before continuing")
        st.image(pending, channels="BGR", width=preview_width(pending, PREVIEW_SIZES[size]))
        return
    guided_frame = draw_document_guide(frame, assessment)
    st.image(
        resize_for_display(guided_frame, max_dim=PREVIEW_SIZES[size]),
        channels="BGR",
        width=preview_width(frame, PREVIEW_SIZES[size]),
    )
    if assessment.color == "green":
        st.success(assessment.message)
    elif assessment.color == "yellow":
        st.warning(assessment.message)
    else:
        st.error(assessment.message)

def _render_phone_camera(
    auto_enhance: bool,
    camera_selection: str,
    orientation: int,
) -> None:
    capture = st.session_state.pop("_stream_camera_capture", None)
    if capture is not None:
        _stage_camera_capture(
            capture["image"],
            capture["label"],
            auto_enhance,
        )
        st.session_state["_stream_capture_digest"] = st.session_state.document_digest

    camera = st.session_state.get("scrcpy_camera")
    if camera is not None and (
        camera.camera_selection != camera_selection
        or camera.orientation != orientation
    ):
        _stop_phone_camera()
        camera = None
    if camera is None:
        st.caption(
            "Connect an Android 12+ phone with USB debugging enabled. "
            "Approve any camera prompt on the phone."
        )
        if st.button("Connect phone camera", type="primary"):
            try:
                camera = ScrcpyCamera(
                    camera_selection=camera_selection,
                    orientation=orientation,
                )
                camera.start()
            except (OSError, RuntimeError) as exc:
                st.error(f"Could not start the phone camera: {exc}")
            else:
                st.session_state["scrcpy_camera"] = camera
                st.session_state["_phone_scroll_to_preview"] = True
                st.rerun()
    else:
        st.caption(f"Phone camera source: {camera.camera_label}")
        if st.button("Stop phone camera"):
            _stop_phone_camera()
            st.rerun()
        auto_capture = st.toggle(
            "Auto capture when the page is clear",
            key="phone_auto_capture",
            help="Captures after the guide stays green and in focus for about one second.",
        )
        with st.container(key="phone-camera-preview"):
            _render_stream_camera_preview(camera, auto_capture, "phone")
        if st.session_state.pop("_phone_scroll_to_preview", False):
            _scroll_to_stream_camera_preview("phone")

    if st.session_state.get("_stream_capture_digest"):
        _display_staged_image(
            st.session_state["_stream_capture_digest"],
            auto_enhance,
        )


def _render_http_camera(auto_enhance: bool) -> None:
    capture = st.session_state.pop("_stream_camera_capture", None)
    if capture is not None:
        _stage_camera_capture(
            capture["image"],
            capture["label"],
            auto_enhance,
        )
        st.session_state["_stream_capture_digest"] = st.session_state.document_digest

    camera = st.session_state.get("http_camera")
    if camera is None:
        st.caption(f"Live preview from {DEFAULT_HTTP_CAMERA_URL}")
        if st.button("Connect HTTP camera stream", type="primary"):
            try:
                # Forward Android device port 8765 to localhost port 8765
                # so the phone's HTTP camera stream is reachable here.
                import subprocess as _subprocess

                _subprocess.run(
                    ["adb", "forward", "tcp:8765", "tcp:8765"],
                    capture_output=True,
                    timeout=10,
                )
                camera = HttpCameraStream()
                camera.start()
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Could not start the HTTP camera stream: {exc}")
            else:
                st.session_state["http_camera"] = camera
                st.session_state["_http_scroll_to_preview"] = True
                st.rerun()
    else:
        st.caption(f"HTTP camera stream: {camera.url}")
        if st.button("Stop HTTP camera stream"):
            _stop_http_camera()
            st.rerun()
        auto_capture = st.toggle(
            "Auto capture when the page is clear",
            key="http_auto_capture",
            help="Captures after the guide stays green and in focus for about one second.",
        )
        with st.container(key="http-camera-preview"):
            _render_stream_camera_preview(camera, auto_capture, "http")
        if st.session_state.pop("_http_scroll_to_preview", False):
            _scroll_to_stream_camera_preview("http")

    if st.session_state.get("_stream_capture_digest"):
        _display_staged_image(
            st.session_state["_stream_capture_digest"],
            auto_enhance,
        )


def _run_extraction(auto_enhance: bool) -> None:
    """Run Surya OCR + validation on the currently staged image path."""
    if not st.session_state.file_path:
        st.error("No image ready. Upload or capture a document first.")
        return
    st.session_state.current_session_id = None
    st.session_state.extracted_fields = {}
    st.session_state.extracted_text = ""
    st.session_state.validation_issues = []
    st.session_state.line_items = []
    st.session_state.pop("line_ai_notice", None)
    st.session_state.pop("fields_reviewed", None)
    st.session_state.pop("block_reviewed", None)
    with st.spinner("Running Surya OCR extraction..."):
        try:
            if Path(st.session_state.file_path).suffix.lower() == ".pdf":
                source_pages = load_document_pages(st.session_state.file_path)
                page_images = [
                    _prepare_image_data(page, auto_enhance)[0]
                    for page in source_pages
                ]
            else:
                img_bgr = st.session_state.get("prepared_image")
                if img_bgr is None:
                    img_bgr = load_image(st.session_state.file_path)
                    img_bgr = _prepare_image_for_ocr(img_bgr, auto_enhance)
                    if img_bgr is None:
                        return
                page_images = [img_bgr]
            img_bgr = page_images[0]
            result = extract_pages(st.session_state.ocr, page_images)
            st.session_state.ocr_confidence = result.confidence
            st.session_state.ocr_engine_name = st.session_state.ocr.last_engine
            st.session_state.ocr_warning = st.session_state.ocr.last_warning
            st.session_state.extracted_text = result.text
            st.session_state.ocr_page_texts = result.page_texts or [result.text]
            st.session_state.reviewed_page_texts = list(st.session_state.ocr_page_texts)
            st.session_state.ocr_run_id = uuid.uuid4().hex
            st.session_state.ocr_file_path = st.session_state.file_path
            st.session_state.ocr_filename = st.session_state.filename
            st.session_state.ocr_blocks = result.boxes
            st.session_state.ocr_image = img_bgr.copy()
            st.session_state.ocr_page_images = page_images
            st.session_state.ocr_run_language = "auto"
            st.session_state.ocr_run_handwriting = st.session_state.handwriting_mode
            st.session_state.ocr_document_type = (
                "Scans" if st.session_state.handwriting_mode else st.session_state.document_type
            )
            if st.session_state.ocr_run_handwriting:
                st.session_state.reviewed_writing = result.text
                sid = new_session_id()
                save_handwriting_detection(
                    sid, st.session_state.ocr_filename or "handwriting",
                    st.session_state.ocr_file_path, result.text, db_path=current_db(),
                )
                st.session_state.current_session_id = sid
                st.session_state.extracted_fields = {}
                st.session_state.original_fields = {}
                st.session_state["_requested_page"] = "Review"
                st.rerun()
            if st.session_state.ocr_document_type in ("Forms", "Scans"):
                sid = new_session_id()
                save_text_document(sid, result.text, current_db())
                st.session_state.current_session_id = sid
                st.session_state.reviewed_writing = result.text
                st.session_state.extracted_fields = {}
                st.session_state["_requested_page"] = "Review"
                st.rerun()
            extracted_fields = parse_fields_from_text(result.text)
            st.session_state.extracted_fields = st.session_state.ocr.auto_correct_fields(
                extracted_fields
            )
            st.session_state.original_fields = dict(extracted_fields)

            # --- QR / Barcode detection for all document types ---
            # Scanned data is classified locally (url, invoice, product, phone, etc.)
            # and stored as searchable text when usable.
            try:
                qr_result = detect_qr_barcode(img_bgr)
                if qr_result.all_text:
                    existing_notes = st.session_state.extracted_fields.get("notes", "")
                    qr_block = (
                        f"\n\n--- QR/Barcode ---\n{qr_result.all_text}"
                    )
                    st.session_state.extracted_fields["notes"] = (
                        existing_notes + qr_block
                    )

                    # Store usable QR/barcode data in dedicated fields
                    if qr_result.qr_text and qr_result.usable:
                        st.session_state.extracted_fields["qr_code"] = qr_result.qr_text
                    if qr_result.barcode_text and qr_result.usable:
                        st.session_state.extracted_fields["barcode"] = qr_result.barcode_text

                    # If QR/barcode data looks like an invoice number and none found yet,
                    # use it as the invoice number
                    if (
                        qr_result.data_type == "invoice"
                        and st.session_state.extracted_fields.get("invoice_number") == "-"
                    ):
                        st.session_state.extracted_fields["invoice_number"] = (
                            qr_result.qr_text or qr_result.barcode_text
                        )

                    st.session_state.original_fields = dict(
                        st.session_state.extracted_fields
                    )
            except Exception:
                pass
            if not st.session_state.extracted_fields.get("barcode"):
                barcode_candidate = barcode_candidate_from_text(result.text)
                if barcode_candidate:
                    st.session_state.extracted_fields["barcode"] = barcode_candidate
                    st.session_state.extracted_fields["notes"] = (
                        st.session_state.extracted_fields.get("notes", "")
                        + "\nBarcode number read from OCR text. Verify against the printed barcode."
                    ).strip()
                    st.session_state.original_fields = dict(st.session_state.extracted_fields)

            # --- Local document understanding for Invoices and Bills ---
            # All header fields (vendor, invoice number, date, PO, subtotal, total, notes)
            # go through the local parser so they are understood correctly.
            if st.session_state.ocr_document_type in ("Invoices", "Bills"):
                try:
                    understood = parse_invoice_document(result.text)
                    st.session_state.line_items = understood.get("line_items", [])
                    ai_fields = {}
                    if st.session_state.get("use_local_line_ai", True):
                        try:
                            ai_data = extract_invoice_data(
                                result.text, st.session_state.get("llama_invoice_model")
                            )
                            ai_fields = {
                                key: ai_data.get(key, "") for key in (
                                    "vendor", "address", "invoice_number", "date",
                                    "subtotal", "tax", "total",
                                )
                            }
                            ai_items = ai_data["items"]
                            parsed_items = st.session_state.line_items
                            grounded_parser = ground_items(parsed_items, result.text)
                            if (
                                ai_items
                                and len(ai_items) >= len(parsed_items)
                                and item_quality(ai_items) >= item_quality(grounded_parser)
                            ):
                                st.session_state.line_items = ai_items
                                st.session_state["line_ai_notice"] = (
                                    "Local AI results selected after OCR and arithmetic checks."
                                )
                            elif ai_items:
                                st.session_state["line_ai_notice"] = (
                                    "Local AI results did not improve row coverage or numeric accuracy. "
                                    "Built-in parser results are shown."
                                )
                            else:
                                st.session_state["line_ai_notice"] = "Local AI found no items. Local parser results are shown."
                        except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, requests.RequestException) as exc:
                            st.session_state["line_ai_notice"] = (
                                f"Local AI unavailable or returned an invalid response ({exc}). "
                                "Local parser results are shown."
                            )
                    else:
                        st.session_state["line_ai_notice"] = "Local AI is disabled. Showing OCR parser results."
                    print(f"[Rysera AI] {st.session_state['line_ai_notice']}", flush=True)

                    # Override header fields with local understanding results
                    field_map = {
                        "vendor": understood.get("vendor", "-"),
                        "address": understood.get("address", "-"),
                        "invoice_number": understood.get("invoice_number", "-"),
                        "phone_number": understood.get("phone_number", "-"),
                        "date": understood.get("date", "-"),
                        "unit": understood.get("unit", "-"),
                        "operator": understood.get("operator", "-"),
                        "subtotal": understood.get("subtotal", "-"),
                        "tax": understood.get("tax", "-"),
                        "total": understood.get("total", "-"),
                    }
                    field_map.update({
                        key: value for key, value in ai_fields.items() if value
                    })
                    # Merge notes: keep OCR notes + parsed understanding notes
                    understood_notes = understood.get("raw_text", "")
                    existing_notes = st.session_state.extracted_fields.get("notes", "")
                    field_map["notes"] = (existing_notes + "\n\n" + understood_notes).strip()

                    for key, value in field_map.items():
                        if value and value != "-":
                            st.session_state.extracted_fields[key] = value

                    # Ensure all expected fields have a value (use "-" for empty)
                    for key in FIELD_KEYS:
                        if not st.session_state.extracted_fields.get(key):
                            st.session_state.extracted_fields[key] = "-"

                    st.session_state.original_fields = dict(
                        st.session_state.extracted_fields
                    )
                except Exception:
                    st.session_state.line_items = []
        except Exception as exc:  # pragma: no cover
            st.error(f"Extraction failed: {exc}")
            return

    prior = list_sessions(db_path=current_db(), limit=1000)
    existing_numbers = [s.get("session_id", "") for s in prior]
    st.session_state.validation_issues = run_all_validations(
        st.session_state.extracted_fields,
        existing_invoice_numbers=existing_numbers,
    )
    sid = save_current_extraction(auto_saved=True)
    # Save line items for Invoices/Bills
    doc_type = st.session_state.get("ocr_document_type", "")
    if doc_type in ("Invoices", "Bills"):
        try:
            save_line_items(
                sid,
                st.session_state.get("line_items", []),
                db_path=current_db(),
            )
        except Exception:
            pass
    st.session_state["_requested_page"] = "Review"
    st.rerun()


def render_upload_tab() -> None:
    st.subheader("Capture a document")
    st.caption("Select a type and add a file or camera capture.")
    button_selector(
        "Document type",
        ["Invoices", "Forms", "Scans", "Bills"],
        "document_type",
        columns=3,
        default="Invoices",
    )
    st.caption("Handwriting is always saved to Scans. Bills are stored in a separate bills.db database.")
    if st.session_state.document_type in ("Invoices", "Bills"):
        st.checkbox(
            "Use local AI for line items",
            value=True,
            key="use_local_line_ai",
            help="Uses the configured local model server. Falls back to the built-in parser if unavailable.",
        )
        if st.session_state.get("use_local_line_ai", True):
            st.selectbox(
                "Llama invoice model", LLAMA_MODELS,
                key="llama_invoice_model",
                index=LLAMA_MODELS.index(DEFAULT_LLAMA_MODEL),
                format_func=MODEL_LABELS.get,
                help="Loads the selected cached model when extraction needs it.",
            )
    st.checkbox(
        "Handwriting mode", key="handwriting_mode",
        help="Preserves faint strokes with gentle contrast enhancement. Surya handwriting accuracy varies.",
        on_change=lambda: st.session_state.update(
            ocr=create_ocr_engine(st.session_state.handwriting_mode)
        ),
    )
    mode = button_selector(
        "Input method",
        ["📁 Upload file", "📷 Camera capture"],
        "capture_input_mode",
        columns=2,
        default="📁 Upload file",
    )
    col_enhance = st.columns(2)
    with col_enhance[0]:
        auto_enhance = st.checkbox("Auto image enhancement (deskew + contrast)", value=True)
    with col_enhance[1]:
        run_ocr = st.button("Run extraction", type="primary", width="stretch")

    # ---------------- Camera path ----------------
    if mode == "📷 Camera capture":
        source = button_selector(
            "Camera source",
            [
                "Computer camera",
                "Phone Front cam (scrcpy)",
                "Phone Back cam (scrcpy)",
                "HTTP camera stream",
            ],
            "camera_source",
            columns=3,
            default="Computer camera",
        )
        if source in ("Phone Front cam (scrcpy)", "Phone Back cam (scrcpy)"):
            _stop_http_camera()
            selection = "1" if source == "Phone Front cam (scrcpy)" else "0"
            _render_phone_camera(auto_enhance, selection, 0)
        elif source == "HTTP camera stream":
            _stop_phone_camera()
            _render_http_camera(auto_enhance)
        else:
            _stop_phone_camera()
            _stop_http_camera()
            auto_capture_cam = st.toggle(
                "Auto-capture when document detected",
                key="computer_auto_capture",
                help="Automatically saves the capture when a document (invoice/bill/paper) is detected — ignores people.",
            )
            cam_result = camera_input(
                label="Point camera at the page. Capture only documents (invoices, bills, papers).",
                key="camera_input",
            )
            if cam_result and cam_result.get("image"):
                data_url = cam_result["image"]
                _, b64 = data_url.split(",", 1)
                img_bytes = base64.b64decode(b64)
                cam_label = cam_result.get("camera_label") or "Selected camera"

                assessment = assess_document_frame(
                    cv2.imdecode(
                        np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                )

                if assessment.color == "red":
                    st.error(
                        f"❌ No document detected ({assessment.message}). "
                        "Only invoices, bills, and papers are captured — not people."
                    )
                    return

                if auto_capture_cam and assessment.color != "green":
                    st.info(
                        f"⏳ Waiting for a clear document ({assessment.message}). "
                        "Position an invoice, bill, or paper in view."
                    )
                    return

                if _assess_captured_image(img_bytes, auto_enhance, cam_label):
                    if auto_capture_cam:
                        st.success("✅ Document captured automatically.")


    # ---------------- File upload path ----------------
    else:
        _stop_phone_camera()
        _stop_http_camera()
        uploaded = st.file_uploader(
            "Choose a PDF, JPG, or PNG file",
            type=["pdf", "jpg", "jpeg", "png"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            try:
                source_digest = hashlib.sha256(uploaded.getbuffer()).hexdigest()
                if (
                    st.session_state.get("document_digest") != source_digest
                    or not st.session_state.file_path
                ):
                    st.session_state.file_path = save_uploaded_file(uploaded)
                    st.session_state.document_digest = source_digest
                    st.session_state.prepared_image_digest = None
                    st.session_state.prepared_image = None
                st.session_state.filename = uploaded.name
                _display_staged_image(source_digest, auto_enhance)
            except Exception as exc:  # pragma: no cover
                st.error(f"Failed to prepare image: {exc}")

    # Run extraction when button clicked
    if run_ocr:
        _run_extraction(auto_enhance)


def _assess_captured_image(
    img_bytes: bytes, auto_enhance: bool, cam_label: str
) -> bool:
    """Run document detection on a captured computer-camera image.

    Returns True if the image contains a document and was staged for OCR.
    Returns False if no document was detected (e.g. a person) and the capture
    was rejected.
    """
    import base64

    nparr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("Could not read the captured image.")
        return False

    assessment = assess_document_frame(frame)

    if assessment.color == "red":
        st.error(
            f"❌ No document detected ({assessment.message}). "
            "Please position an invoice, bill, or paper in front of the camera."
        )
        return False

    if assessment.color == "yellow":
        st.warning(
            f"⚠️ {assessment.message} "
            "Position the document fully in view for best results."
        )

    # Document detected (green or yellow) — stage it for OCR.
    source_digest = hashlib.sha256(img_bytes).hexdigest()
    if (
        st.session_state.get("document_digest") != source_digest
        or not st.session_state.file_path
    ):
        ensure_upload_dir()
        cam_name = f"capture_{uuid.uuid4().hex[:8]}.jpg"
        cam_path = str(UPLOAD_DIR / cam_name)
        with open(cam_path, "wb") as f:
            f.write(img_bytes)
        st.session_state.camera_name = cam_name
        st.session_state.camera_path = cam_path
        st.session_state.file_path = cam_path
        st.session_state.document_digest = source_digest
        st.session_state.prepared_image_digest = None
        st.session_state.prepared_image = None
    st.session_state.filename = Path(st.session_state.file_path).name
    st.caption(f"📷 Camera: {cam_label} — {assessment.message}")
    _display_staged_image(source_digest, auto_enhance)
    return True



def render_invoice_review() -> None:
    st.subheader("Invoice Review")
    if not st.session_state.extracted_fields:
        st.info("No fields extracted yet. Go to 'Upload & Extract' first.")
        return

    issues = st.session_state.validation_issues
    if issues:
        st.divider()
        st.subheader("⚠ Validation results")
        for issue in issues:
            if issue.severity == "error":
                st.error(f"[{issue.field}] {issue.message}")
            elif issue.severity == "warning":
                st.warning(f"[{issue.field}] {issue.message}")
            else:
                st.info(f"[{issue.field}] {issue.message}")
        st.divider()

    # Side-by-side: raw text (left) + editable form (right)
    left, right = st.columns([1, 1])
    with left:
        st.caption("Raw OCR text")
        page_texts = st.session_state.get("ocr_page_texts") or [
            st.session_state.extracted_text
        ]
        run_id = st.session_state.get("ocr_run_id", "")
        page_index = 0
        if len(page_texts) > 1:
            page_index = st.selectbox(
                "OCR page",
                range(len(page_texts)),
                format_func=lambda index: f"Page {index + 1}",
                key=f"ocr_review_page_{run_id}",
            )
        if st.session_state.get("ocr_engine_name"):
            st.caption(f"Recognition engine {st.session_state.ocr_engine_name}")
        if st.session_state.get("ocr_warning"):
            st.warning(st.session_state.ocr_warning)
        if st.session_state.get("ocr_confidence") is not None:
            st.caption(
                f"OCR model confidence {st.session_state.ocr_confidence:.0%} "
                "(not measured accuracy). Review the text for errors."
            )
        st.text_area(
            "OCR output",
            value=page_texts[page_index],
            height=420,
            label_visibility="collapsed",
            key=f"ocr_output_{run_id}_{page_index}",
            disabled=len(page_texts) > 1,
        )
    with right:
        st.caption("Editable fields (correct before saving)")
        with st.form("field_editor"):
            updated: dict[str, str] = {}
            for key in FIELD_KEYS:
                current = st.session_state.extracted_fields.get(key, "")
                updated[key] = st.text_input(key.replace("_", " ").title(), value=current)
            submitted = st.form_submit_button("Save corrections", type="primary")
            if submitted:
                st.session_state.pop("fields_reviewed", None)
                # Log corrections vs previous values
                for key, new_val in updated.items():
                    old_val = st.session_state.extracted_fields.get(key, "")
                    if new_val != old_val:
                        if st.session_state.current_session_id:
                            update_field(
                                st.session_state.current_session_id,
                                key,
                                new_val,
                                old_val,
                                db_path=current_db(),
                            )
                st.session_state.extracted_fields = updated
                # Re-validate after corrections
                prior = list_sessions(db_path=current_db(), limit=1000)
                existing_numbers = [
                    s.get("session_id", "")
                    for s in prior
                    if s.get("session_id") != st.session_state.current_session_id
                ]
                st.session_state.validation_issues = run_all_validations(
                    updated, existing_invoice_numbers=existing_numbers
                )
                save_current_extraction()
                st.success("Corrections saved to the invoice archive.")

    # --- Line items (Invoices & Bills) ---
    doc_type = st.session_state.get("ocr_document_type", "")
    if doc_type in ("Invoices", "Bills"):
        st.divider()
        st.subheader("📦 Line Items (editable)")
        if notice := st.session_state.get("line_ai_notice"):
            st.caption(notice)
        st.caption("Review and correct the detected line items. The item sum excludes taxes and discounts unless included in Amount.")

        items = st.session_state.get("line_items", [])
        if not items:
            st.info("No line items detected automatically. You can add items manually below.")

        # Build editable dataframe
        import pandas as pd

        df = pd.DataFrame(items) if items else pd.DataFrame(
            columns=["line_no", "product", "price", "qty", "amount"]
        )
        # Ensure all columns exist
        for col in ["line_no", "product", "price", "qty", "amount"]:
            if col not in df.columns:
                df[col] = ""

        edited = st.data_editor(
            df,
            num_rows="dynamic",
            width="stretch",
            key=f"line_items_editor_{st.session_state.get('ocr_run_id', 'manual')}",
            column_config={
                "line_no": st.column_config.TextColumn("Ln", width="small"),
                "product": st.column_config.TextColumn("Product", width="large"),
                "price": st.column_config.TextColumn("Price", width="small"),
                "qty": st.column_config.TextColumn("Qty", width="small"),
                "amount": st.column_config.TextColumn("Amount", width="small"),
            },
        )

        # Recompute totals from amounts
        try:
            amounts = []
            for v in edited["amount"].tolist():
                v_clean = str(v).replace(",", "").strip()
                amounts.append(float(v_clean) if v_clean else 0.0)
            computed_total = sum(amounts)
        except Exception:
            computed_total = 0.0

        st.caption(f"Computed total from line items: **{computed_total:,.2f}**")

        col_save_items, _ = st.columns([2, 3])
        with col_save_items:
            if st.button("💾 Save line items", type="primary", key="save_line_items_btn"):
                cleaned_items = []
                for _, row in edited.iterrows():
                    cleaned_items.append({
                        "line_no": str(row.get("line_no", "")).strip(),
                        "product": str(row.get("product", "")).strip(),
                        "price": str(row.get("price", "")).strip(),
                        "qty": str(row.get("qty", "")).strip(),
                        "amount": str(row.get("amount", "")).strip(),
                    })
                # Remove empty rows
                cleaned_items = [
                    it for it in cleaned_items
                    if it["product"] or it["amount"] or it["line_no"]
                ]
                st.session_state.line_items = cleaned_items
                if st.session_state.current_session_id:
                    save_line_items(
                        st.session_state.current_session_id,
                        cleaned_items,
                        db_path=current_db(),
                    )
                    st.success(f"Saved {len(cleaned_items)} line item(s).")

    with st.expander("Learning from reviewed text"):
        st.caption(
            "Save examples only after checking them against the document. "
            "Agree to each image/document below, then train once on all agreed items."
        )
        if "fine_tune_queue" not in st.session_state:
            st.session_state.fine_tune_queue = []

        agreed = st.checkbox("I have checked all extracted fields", key="fields_reviewed")

        if agreed:
            if st.button("Agree & save for fine-tuning", key="save_fine_tune_pair"):
                save_training_pair(
                    st.session_state.current_session_id or new_session_id(),
                    st.session_state.get("ocr_file_path") or st.session_state.file_path,
                    st.session_state.extracted_text,
                    st.session_state.extracted_fields,
                    original_fields=st.session_state.get("original_fields", {}),
                    language=st.session_state.get("ocr_run_language", ""),
                    handwriting=st.session_state.get("ocr_run_handwriting", False),
                )
                st.session_state.fine_tune_queue.append({
                    "session_id": st.session_state.current_session_id or new_session_id(),
                    "filename": st.session_state.get("ocr_filename") or st.session_state.filename or "document",
                })
                st.success("Saved for fine-tuning. Agree to remaining images, then train.")

        if st.session_state.fine_tune_queue:
            st.info(
                f"{len(st.session_state.fine_tune_queue)} document(s) agreed for fine-tuning. "
                "Train once on all agreed documents."
            )
            if st.button(
                "Train fine-tune model on all agreed documents",
                type="primary",
                key="train_fine_tune_all",
            ):
                result = train_self_learning()
                st.session_state.fine_tune_queue = []
                st.success(f"Training complete. {result['rules']} repeated corrections learned.")

        render_block_review()

    # Save session / status controls
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("💾 Save session to database", width="stretch"):
            sid = save_current_extraction()
            st.session_state.current_session_id = sid
            st.success(f"Session saved: {sid}")
    with col2:
        status_opts = {"Pending": "Pending", "Verified": "Verified", "Rejected": "Rejected"}
        status_choice_key = (
            f"current_session_status_choice_{st.session_state.get('current_session_id') or 'unsaved'}"
        )
        chosen = button_selector(
            "Set status",
            list(status_opts),
            status_choice_key,
            columns=3,
            default="Pending",
        )
        if (
            st.button("Apply status", width="stretch")
            and st.session_state.current_session_id
            and chosen is not None
        ):
            set_status(st.session_state.current_session_id, chosen, db_path=current_db())
            st.success(f"Status set to {chosen}.")
    with col3:
        if st.button("🗑 Clear current extraction", width="stretch"):
            reset_extraction_state()
            st.rerun()


def render_block_review() -> None:
    blocks = st.session_state.get("ocr_blocks", [])
    images = st.session_state.get("ocr_page_images") or []
    if not images and st.session_state.get("ocr_image") is not None:
        images = [st.session_state.ocr_image]
    if blocks and images:
        if "fine_tune_blocks" not in st.session_state:
            st.session_state.fine_tune_blocks = []

        run_id = st.session_state.get("ocr_run_id", "")
        selected_page = st.session_state.get(f"ocr_review_page_{run_id}", 0)
        page_index = selected_page if 0 <= selected_page < len(images) else 0
        page_blocks = [
            block for block in blocks
            if block.get("page_index", 0) == page_index
        ]
        if not page_blocks:
            st.info(f"No recognized text blocks on page {page_index + 1}.")
            return
        index = button_selector(
            "Choose a text block to transcribe",
            range(len(page_blocks)),
            f"review_block_selection_{run_id}_{page_index}",
            columns=3,
            default=0,
            format_func=lambda i: f"{i + 1}. {page_blocks[i]['text'][:65]}",
        )
        if index is None:
            return
        block = page_blocks[index]
        image = images[page_index]
        x0, y0, x1, y1 = map(int, block["bbox"])
        crop = image[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if crop.size:
            st.image(to_pil(crop), caption="Source block")
            transcription = st.text_area(
                "Correct transcription of this block", value=block["text"],
                key=f"transcription_{run_id}_{page_index}_{index}",
            )
            confirmed = st.checkbox(
                "I checked this transcription",
                key=f"block_reviewed_{run_id}_{page_index}_{index}",
            )
            if st.button("Save transcription for fine tuning", disabled=not confirmed):
                save_reviewed_block(
                    image, block["bbox"], transcription,
                    st.session_state.get("ocr_run_language", ""),
                    st.session_state.get("ocr_run_handwriting", False),
                )
                st.session_state.fine_tune_blocks.append({
                    "run_id": run_id,
                    "page_index": page_index,
                    "block_index": index,
                    "text": transcription,
                })
                st.success("Saved for fine-tuning. Add more blocks, then train below.")

        if st.session_state.fine_tune_blocks:
            st.info(
                f"{len(st.session_state.fine_tune_blocks)} block(s) queued for fine-tuning."
            )
            train_col, _ = st.columns([2, 3])
            with train_col:
                if st.button(
                    "Train fine-tune model on all queued blocks",
                    type="primary",
                    key="train_blocks_fine_tune",
                ):
                    # Blue label while training
                    with st.status(label="Training fine-tune model...", state="running") as status:
                        try:
                            result = train_self_learning()
                            st.session_state.fine_tune_blocks = []
                            status.update(
                                label=f"Training complete — {result['rules']} rules learned.",
                                state="complete",
                            )
                        except Exception as exc:
                            status.update(label=f"Training failed: {exc}", state="error")



def _save_reviewed_page_text(page_index: int, widget_key: str) -> None:
    page_texts = list(
        st.session_state.get("reviewed_page_texts")
        or st.session_state.get("ocr_page_texts")
        or []
    )
    if 0 <= page_index < len(page_texts):
        page_texts[page_index] = st.session_state[widget_key]
        st.session_state.reviewed_page_texts = page_texts


def render_writing_review() -> None:
    handwritten = st.session_state.get("ocr_run_handwriting", False)
    st.subheader("Writing Review" if handwritten else "Document Review")
    st.caption(f"Automatically saved to {current_db().name}. Apply changes to update the saved text.")
    images = st.session_state.get("ocr_page_images") or []
    if not images and st.session_state.get("ocr_image") is not None:
        images = [st.session_state.ocr_image]
    if not images:
        st.info("Extract a handwritten document first.")
        return
    left, right = st.columns(2)
    run_id = st.session_state.get("ocr_run_id", "")
    page_texts = st.session_state.get("reviewed_page_texts") or (
        st.session_state.get("ocr_page_texts") or [st.session_state.extracted_text]
    )
    with left:
        page_index = 0
        if len(images) > 1:
            page_index = st.selectbox(
                "Source PDF page",
                range(len(images)),
                format_func=lambda index: f"Page {index + 1}",
                key=f"ocr_review_page_{run_id}",
            )
        image = images[page_index]
        caption = (
            f"Source document — page {page_index + 1} of {len(images)}"
            if len(images) > 1 else "Source document"
        )
        st.image(to_pil(resize_for_display(image)), caption=caption)
    with right:
        page_text = page_texts[page_index] if page_index < len(page_texts) else ""
        text_key = f"writing_review_text_{run_id}_{page_index}"
        text = st.text_area(
            "Correct the recognized text",
            value=page_text,
            key=text_key,
            on_change=_save_reviewed_page_text,
            args=(page_index, text_key),
            height=420,
        )
        submitted = st.button(
            "Apply review",
            type="primary",
            key=f"apply_writing_review_{run_id}_{page_index}",
        )
        if submitted:
            reviewed_pages = list(
                st.session_state.get("reviewed_page_texts") or page_texts
            )
            reviewed_pages[page_index] = text
            st.session_state.reviewed_page_texts = reviewed_pages
            if len(reviewed_pages) > 1:
                reviewed_text = "\n\n".join(
                    f"--- Page {index + 1} ---\n{page_text}"
                    for index, page_text in enumerate(reviewed_pages)
                )
            else:
                reviewed_text = reviewed_pages[0]
            st.session_state.reviewed_writing = reviewed_text
            sid = st.session_state.current_session_id
            if handwritten:
                save_handwriting_detection(
                    sid, st.session_state.get("ocr_filename") or "handwriting",
                    st.session_state.get("ocr_file_path") or "",
                    st.session_state.extracted_text,
                    reviewed_text=reviewed_text,
                    db_path=current_db(),
                )
            else:
                save_text_document(sid, reviewed_text, current_db())
            if text.strip():
                h, w = image.shape[:2]
                save_reviewed_block(image, (0, 0, w, h), text, "auto", handwritten)
            set_status(sid, "Verified", db_path=current_db())
            st.success(f"Writing review saved automatically: {sid}")

    with st.expander("Review blocks for fine tuning"):
        render_block_review()


def render_review() -> None:
    if st.session_state.get("ocr_document_type") in ("Forms", "Scans"):
        render_writing_review()
    else:
        render_invoice_review()


def render_database_tab() -> None:
    st.subheader("Document archive")
    collection = button_selector(
        "Archive",
        list(DB_FILES),
        "archive_collection",
        default=next(iter(DB_FILES), None),
    )
    if collection is None:
        st.info("No archives are available.")
        return
    archive_db = DB_FILES[collection]
    col_search, col_status = st.columns([2, 1])
    with col_search:
        search = st.text_input("Search by session ID, vendor, or filename", placeholder="e.g. INV-AB12CD34")
    with col_status:
        status_filter = button_selector(
            "Filter by status",
            ["All", "Pending", "Verified", "Rejected"],
            "archive_status_filter",
            columns=2,
            default="All",
        )
    status = None if status_filter == "All" else status_filter

    sessions = list_sessions(db_path=archive_db, search=search or None, status=status)
    total = count_sessions(db_path=archive_db, search=search or None, status=status)

    st.caption(f"{total} session(s) found")
    if not sessions:
        st.info("No sessions in the database yet.")
        return

    for s in sessions:
        cached_tag = " (cached)" if s.get("is_cached") else ""
        with st.expander(f"{s['session_id']} — {s['filename']} ({s['status']}){cached_tag}", expanded=False):
            st.write(f"**Created:** {s['created_at']}  |  **Updated:** {s['updated_at']}")
            detail = get_session(s["session_id"], db_path=archive_db)
            if detail:
                for f in detail["fields"]:
                    tag = " ✏" if f["is_corrected"] else ""
                    conf = f" (conf {f['confidence']:.2f})" if f['confidence'] else ""
                    st.write(f"{f['name']}{tag}: **{f['value']}**{conf}")

                # Show line items for Invoices/Bills
                if collection in ("Invoices", "Bills"):
                    items = get_line_items(s["session_id"], db_path=archive_db)
                    if items:
                        st.caption("Line Items:")
                        for it in items:
                            st.write(
                                f"#{it['line_no']} {it['product']} — "
                                f"Price: {it['price']} Qty: {it['qty']} Amount: {it['amount']}"
                            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Delete", key=f"del_{s['session_id']}", type="secondary"):
                    delete_session(s["session_id"], db_path=archive_db)
                    st.rerun()


def render_export_tab() -> None:
    st.subheader("Export documents")

    export_mode = button_selector(
        "Export mode",
        ["All databases (Invoices, Forms, Scans, Bills)", "Select one database"],
        "export_mode",
        columns=2,
        default="All databases (Invoices, Forms, Scans, Bills)",
    )

    all_sessions: list[dict] = []

    if export_mode == "All databases (Invoices, Forms, Scans, Bills)":
        for db_name, db_path in DB_FILES.items():
            sessions = list_sessions(db_path=db_path, limit=10000)
            for s in sessions:
                full = get_session(s["session_id"], db_path=db_path)
                if full:
                    full["source_db"] = db_name
                    items = get_line_items(s["session_id"], db_path=db_path)
                    if items:
                        full["line_items"] = items
                    all_sessions.append(full)
    else:
        collection = button_selector(
            "Export from",
            list(DB_FILES),
            "export_collection",
            default=next(iter(DB_FILES), None),
        )
        if collection is None:
            st.info("No archives are available to export.")
            return
        sessions = list_sessions(db_path=DB_FILES[collection], limit=10000)
        if not sessions:
            st.info("No sessions to export.")
            return

        st.write(f"{len(sessions)} session(s) available in {collection}.")

        # Select All / Select None
        sel_col1, sel_col2 = st.columns(2)
        with sel_col1:
            if st.button("☑ Select All", key="export_select_all", width="stretch"):
                for s in sessions:
                    st.session_state[f"export_select_{s['session_id']}"] = True
                st.rerun()
        with sel_col2:
            if st.button("☐ Select None", key="export_select_none", width="stretch"):
                for s in sessions:
                    st.session_state[f"export_select_{s['session_id']}"] = False
                st.rerun()

        st.caption("Select sessions to export:")

        selected_ids: list[str] = []
        for s in sessions:
            selected = st.checkbox(
                f"{s['session_id']} — {s['filename']} ({s['status']})",
                key=f"export_select_{s['session_id']}",
                value=st.session_state.get(f"export_select_{s['session_id']}", False),
            )
            if selected:
                selected_ids.append(s["session_id"])

        if not selected_ids:
            st.info("Select at least one session to export.")
            return

        for sid in selected_ids:
            full = get_session(sid, db_path=DB_FILES[collection])
            if full:
                full["source_db"] = collection
                items = get_line_items(sid, db_path=DB_FILES[collection])
                if items:
                    full["line_items"] = items
                all_sessions.append(full)

    if not all_sessions:
        st.info("No sessions to export.")
        return

    st.write(f"{len(all_sessions)} session(s) ready for export.")

    st.divider()

    from datetime import datetime

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    if export_mode == "All databases (Invoices, Forms, Scans, Bills)":
        base_name = "rysera-all-databases"
    else:
        base_name = collection.lower().replace(" ", "_")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("⬇ Export to CSV", width="stretch", type="primary"):
            path = to_csv(all_sessions, filename=f"{base_name}-{timestamp}.csv")
            st.success(f"Exported to {path}")
    with col2:
        if st.button("⬇ Export to Excel (.xlsx)", width="stretch"):
            path = to_excel(all_sessions, filename=f"{base_name}-{timestamp}.xlsx")
            st.success(f"Exported to {path}")
    with col3:
        if st.button("⬇ Export to JSON", width="stretch"):
            path = to_json(all_sessions, filename=f"{base_name}-{timestamp}.json")
            st.success(f"Exported to {path}")

    st.divider()
    st.caption("Exported files are saved in `data/exports/`.")


# ---------------------------------------------------------------------------
# Config URLs viewer
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).resolve().parent / "config" / "datasets.json"


def load_config_urls() -> dict:
    """Load dataset URL references from config/datasets.json."""
    if not CONFIG_PATH.exists():
        return {"categories": {}, "how_to_add_later": []}
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def render_config_urls() -> None:
    """Display configured dataset URLs grouped by category."""
    config = load_config_urls()
    categories = config.get("categories", {})

    if not categories:
        st.info("No dataset URLs configured yet. Edit `config/datasets.json` to add them.")
        return

    for cat_key, cat in categories.items():
        cat_name = cat_key.replace("_", " ").title()
        with st.expander(f"📂 {cat_name} — {len(cat.get('datasets', []))} dataset(s)", expanded=False):
            st.caption(cat.get("description", ""))
            for ds in cat.get("datasets", []):
                name = ds.get("name", "Unnamed")
                url = ds.get("url", "")
                notes = ds.get("notes", "")
                cols = st.columns([1, 4, 3])
                with cols[0]:
                    st.write(f"**{name}**")
                with cols[1]:
                    if url:
                        st.markdown(f"[Open link]({url})", unsafe_allow_html=True)
                    else:
                        st.write("—")
                with cols[2]:
                    st.caption(notes if notes else "—")


def render_datasets_tab() -> None:
    st.subheader("📊 Datasets")
    st.caption(
        "Drop your own documents into `data/raw/` (PDF/JPG/PNG) and click **Refresh scan**. "
        "Ground-truth JSON files go in `data/ground_truth/`."
    )

    st.divider()
    st.subheader("🔗 Configured dataset URLs")
    st.caption("Curated dataset references for future model training / evaluation.")
    render_config_urls()
    st.divider()

    # Local storage status
    st.subheader("💾 Local storage status")
    st.caption("Checks which packages and datasets are detected in local storage.")
    items = get_all_status()
    sums = summary()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Total checked", sums["total"])
    with c2:
        st.metric("Installed", sums["installed"])
    with c3:
        st.metric("Not detected", sums["not_detected"])

    # Group by kind
    packages = [i for i in items if i.kind == "package"]
    hf = [i for i in items if i.kind == "hf_dataset"]
    raw = [i for i in items if i.kind == "raw_dataset"]

    def _status_row(it):
        mark = "✅" if it.installed else "❌"
        state = "installed" if it.installed else "not detected in local storage"
        return f"{mark} **{it.name}** — {state}" + (f" ({it.detail})" if it.detail else "")

    with st.expander("Python packages", expanded=False):
        for it in packages:
            st.write(_status_row(it))
    with st.expander("Hugging Face datasets (offline)", expanded=False):
        for it in hf:
            st.write(_status_row(it))
            if it.path:
                st.caption(f"Path: {it.path}")
    with st.expander("Raw dataset files", expanded=False):
        for it in raw:
            st.write(_status_row(it))
            if it.path:
                st.caption(f"Path: {it.path}")

    if sums["not_detected"] > 0:
        st.info(
            "Run `python scripts/download_hf_datasets.py` to download missing HF datasets, "
            "or place files in `data/raw/` for raw datasets."
        )

    st.divider()

    col_scan, col_stats = st.columns([2, 1])
    with col_scan:
        if st.button("🔄 Refresh scan of data/raw/", width="stretch"):
            new_ids = dataset_manager.scan_raw()
            st.success(f"Scanned. {len(new_ids)} new item(s) registered.")
    with col_stats:
        stats = dataset_manager.stats()
        st.metric("Total items", stats["total"])
        st.metric("Raw", stats["raw"])
        st.metric("Test set", stats["test"])
        st.metric("With ground truth", stats["with_ground_truth"])

    st.divider()

    items = dataset_manager.list_items(limit=200)
    if not items:
        st.info(
            "No dataset items found. Add PDF/JPG/PNG files to `data/raw/` and click "
            "**Refresh scan**."
        )
        return
    total_items = len(dataset_manager.items)
    if total_items > len(items):
        st.info(f"Showing the newest {len(items)} of {total_items:,} registered datasets.")

    # Bulk actions
    st.caption("Bulk actions")
    selected_ids = []
    for it in items:
        cb = st.checkbox(f"{it.item_id} — {it.name}", key=f"ds_cb_{it.item_id}")
        if cb:
            selected_ids.append(it.item_id)

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Move selected → Test set", width="stretch") and selected_ids:
            for iid in selected_ids:
                dataset_manager.move_to_test(iid)
            st.success(f"Moved {len(selected_ids)} item(s) to test set.")
            st.rerun()
    with b2:
        if st.button("Move selected → Raw", width="stretch") and selected_ids:
            for iid in selected_ids:
                dataset_manager.move_to_raw(iid)
            st.success(f"Moved {len(selected_ids)} item(s) back to raw.")
            st.rerun()
    with b3:
        tag_new = st.text_input("Add tag to selected", key="ds_tag_input")
        if st.button("Apply tag", width="stretch") and selected_ids and tag_new:
            for iid in selected_ids:
                dataset_manager.tag(iid, tag_new)
            st.success(f"Tagged {len(selected_ids)} item(s) with '{tag_new}'.")
            st.rerun()

    st.divider()

    # Per-item detail / ground truth
    st.caption("Item details & ground truth")
    for it in items:
        with st.expander(f"{it.item_id} — {it.name}  [{it.split}]", expanded=False):
            st.write(f"**Added:** {it.added_at}")
            st.write(f"**Original:** {it.original_path}")
            st.write(f"**Tags:** {', '.join(it.tags) if it.tags else '—'}")
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Ground truth fields (JSON)")
                existing_gt = dataset_manager.get_ground_truth(it.item_id) or {}
                gt_text = st.text_area(
                    "Field values",
                    value=json.dumps(existing_gt, indent=2),
                    height=150,
                    key=f"ds_gt_{it.item_id}",
                    help='Example: {"vendor":"Acme","total":"120.00","date":"2024-01-01"}',
                )
                if st.button("Save ground truth", key=f"ds_save_gt_{it.item_id}"):
                    try:
                        fields = json.loads(gt_text) if gt_text.strip() else {}
                        dataset_manager.set_ground_truth(it.item_id, fields)
                        st.success("Ground truth saved.")
                    except json.JSONDecodeError:
                        st.error("Invalid JSON.")
            with c2:
                st.caption("Actions")
                if st.button("View image", key=f"ds_view_{it.item_id}"):
                    st.session_state["ds_preview_item"] = it.item_id
                if st.button("Delete from index", key=f"ds_del_{it.item_id}", type="secondary"):
                    del dataset_manager.items[it.item_id]
                    dataset_manager._save_index()
                    st.rerun()

    # Image preview
    preview_id = st.session_state.get("ds_preview_item")
    if preview_id:
        it = dataset_manager.get_item(preview_id)
        if it and Path(it.original_path).exists():
            st.image(
                str(it.original_path),
                caption=f"Preview: {it.name}",
                width="stretch",
            )
        if st.button("Close preview"):
            st.session_state.pop("ds_preview_item", None)
            st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@st.cache_resource
def training_jobs():
    return TrainingJobs()


def main() -> None:
    # Check authentication - only needed for Admin Panel
    current_user = get_current_user()

    requested_page = st.session_state.pop("_requested_page", None)
    if requested_page:
        st.session_state["app_page"] = requested_page
        st.session_state["main_page_selection"] = requested_page

    render_header()
    st.divider()

    # Top-right user status and logout
    col_main, col_user = st.columns([4, 1])
    with col_user:
        if current_user:
            st.caption(f"👤 {current_user}")
            if is_admin(current_user) and st.button("⚙️ Admin Panel", width="stretch"):
                st.session_state["app_page"] = "⚙️ Admin Panel"
                st.rerun()
            if st.button("🚪 Logout", width="stretch"):
                clear_session()
                st.session_state["app_page"] = "Upload & Extract"
                st.session_state["main_page_selection"] = "Upload & Extract"
                st.rerun()
        else:
            if st.button("🔐 Admin Login", width="stretch"):
                st.session_state["app_page"] = "⚙️ Admin Panel"
                st.rerun()

    pages = [
        "Upload & Extract",
        "Review",
        "Database & Search",
        "Export",
        "Datasets",
    ]

    # Admin Panel page - only show this, hide main pages
    if st.session_state.get("app_page") == "⚙️ Admin Panel":
        _stop_phone_camera()
        _stop_http_camera()
        if not current_user or not is_admin(current_user):
            render_admin_login()
        else:
            render_admin_page()
        return

    # Main app pages (only show when not on Admin Panel)
    page = st.session_state.get("main_page_selection")
    if page not in pages:
        selected_page = st.session_state.get("app_page")
        page = selected_page if selected_page in pages else pages[0]
        st.session_state["main_page_selection"] = page

    if page != "Upload & Extract":
        _stop_phone_camera()
        _stop_http_camera()

    st.sidebar.title("Workspace")
    for index, page_option in enumerate(pages):
        if st.sidebar.button(
            page_option,
            key=f"workspace_page_{index}",
            type="primary" if page_option == page else "secondary",
            width="stretch",
        ):
            st.session_state["main_page_selection"] = page_option
            st.session_state["app_page"] = page_option
            st.rerun()

    st.session_state["app_page"] = page

    if page == "Upload & Extract":
        render_upload_tab()
    elif page == "Review":
        render_review()
    elif page == "Database & Search":
        render_database_tab()
    elif page == "Export":
        render_export_tab()
    elif page == "Datasets":
        render_datasets_tab()
    else:
        render_datasets_tab()

if __name__ == "__main__":
    main()
