"""Intelligent Form & Invoice Auditor — Streamlit entry point (localhost mode).

Run:  streamlit run app.py
Then open:  http://localhost:8501
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import Counter
from pathlib import Path

import streamlit as st

# Local modules
from src.capture import (
    UPLOAD_DIR,
    deskew,
    enhance_image,
    ensure_upload_dir,
    load_image,
    resize_for_display,
    save_uploaded_file,
    to_pil,
)
from src.database import (
    count_sessions,
    create_session,
    delete_session,
    get_session,
    init_db,
    list_sessions,
    save_fields,
    save_handwriting_detection,
    set_status,
    update_field,
)
from src.export import to_csv, to_excel, to_json
from src.extract import FIELD_KEYS, OCREngine, parse_fields_from_text
from src.validate import run_all_validations
from src.datasets import dataset_manager, SUPPORTED_EXTENSIONS
from src.status import get_all_status, summary
from src.self_learning import (
    save_training_pair, get_training_count, train_self_learning, save_reviewed_block,
)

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
    "Legacy archive": DATA_DIR / "auditor.db",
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
    for key in ("reviewed_writing", "ocr_run_handwriting", "ocr_file_path", "ocr_filename", "ocr_run_id", "ocr_blocks", "ocr_image", "original_fields", "fields_reviewed", "block_reviewed", "review_block_index", "document_digest", "prepared_image", "prepared_ocr_source", "prepared_image_digest", "prepared_auto_enhance"):
        st.session_state.pop(key, None)


def save_current_extraction() -> str:
    """Persist the currently extracted/corrected fields to SQLite.

    Reviewed training examples can be saved separately in the review panel.
    """
    session_id = st.session_state.current_session_id or new_session_id()
    if get_session(session_id, db_path=current_db()) is None:
        create_session(
            session_id=session_id,
            filename=st.session_state.get("ocr_filename") or st.session_state.filename or "unknown",
            file_path=st.session_state.get("ocr_file_path") or st.session_state.file_path or "",
            db_path=current_db(),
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
        if st.button("Help", use_container_width=True):
            st.session_state.help_open = True


def render_help_panel() -> None:
    if not st.session_state.get("help_open", True):
        return
    st.markdown("""
        <style>
        .st-key-help_panel {
            position: fixed; right: 1.25rem; bottom: 1.25rem;
            width: min(300px, 85vw); z-index: 1000;
            background: var(--secondary-background-color, #f0f2f6);
            border: 1px solid #8885; border-radius: 14px;
            padding: 1rem; box-shadow: 0 4px 20px #0002;
        }
        </style>
    """, unsafe_allow_html=True)
    with st.container(key="help_panel"):
        heading, close = st.columns([4, 1])
        heading.markdown("**Quick guide**")
        if close.button("×", key="close_help", help="Close guide"):
            st.session_state.help_open = False
            st.rerun()
        st.caption("Choose a document type, upload or capture it, then open Review. Handwriting mode saves to Scans automatically.")


def _prepare_image_for_ocr(img_bgr, auto_enhance: bool):
    """Enhance + display an image for extraction."""
    try:
        ocr_source = img_bgr
        img_bgr = resize_for_display(img_bgr, max_dim=2200)
        if auto_enhance:
            img_bgr = deskew(img_bgr)
        if ocr_source.shape[:2] == img_bgr.shape[:2]:
            ocr_source = img_bgr
        elif auto_enhance:
            ocr_source = deskew(ocr_source)
        st.session_state.prepared_ocr_source = ocr_source
        if auto_enhance and not st.session_state.handwriting_mode:
            img_bgr = enhance_image(img_bgr)
        st.session_state.prepared_image = img_bgr
        disp = resize_for_display(img_bgr)
        st.image(to_pil(disp), caption="Prepared capture", use_column_width=True)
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
            to_pil(resize_for_display(prepared)),
            caption="Prepared capture",
            use_column_width=True,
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
    st.session_state.pop("fields_reviewed", None)
    st.session_state.pop("block_reviewed", None)
    with st.spinner("Running Surya OCR extraction..."):
        try:
            img_bgr = st.session_state.get("prepared_image")
            if img_bgr is None:
                img_bgr = load_image(st.session_state.file_path)
                img_bgr = _prepare_image_for_ocr(img_bgr, auto_enhance)
                if img_bgr is None:
                    return
            result = st.session_state.ocr.extract(img_bgr)
            st.session_state.ocr_confidence = result.confidence
            st.session_state.ocr_engine_name = st.session_state.ocr.last_engine
            st.session_state.ocr_warning = st.session_state.ocr.last_warning
            st.session_state.extracted_text = result.text
            st.session_state.ocr_run_id = uuid.uuid4().hex
            st.session_state.ocr_file_path = st.session_state.file_path
            st.session_state.ocr_filename = st.session_state.filename
            st.session_state.ocr_blocks = st.session_state.ocr.last_boxes
            st.session_state.ocr_image = img_bgr.copy()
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
        except Exception as exc:  # pragma: no cover
            st.error(f"Extraction failed: {exc}")
            return

    prior = list_sessions(db_path=current_db(), limit=1000)
    existing_numbers = [s.get("session_id", "") for s in prior]
    st.session_state.validation_issues = run_all_validations(
        st.session_state.extracted_fields,
        existing_invoice_numbers=existing_numbers,
    )
    sid = save_current_extraction()
    set_status(sid, "Pending", db_path=current_db())
    st.session_state["_requested_page"] = "Review"
    st.rerun()


def render_upload_tab() -> None:
    st.subheader("Capture a document")
    st.caption("Select a type and add a file or camera capture.")
    st.selectbox("Document type", ["Invoices", "Forms", "Scans"], key="document_type",
                 help="Handwriting is always saved to Scans.")
    st.checkbox(
        "Handwriting mode", key="handwriting_mode",
        help="Preserves faint strokes with gentle contrast enhancement. Surya handwriting accuracy varies.",
        on_change=lambda: st.session_state.update(
            ocr=create_ocr_engine(st.session_state.handwriting_mode)
        ),
    )
    mode = st.radio(
        "Input method",
        options=["📁 Upload file", "📷 Camera capture"],
        index=0,
        horizontal=True,
    )
    col_enhance = st.columns(2)
    with col_enhance[0]:
        auto_enhance = st.checkbox("Auto image enhancement (deskew + contrast)", value=True)
    with col_enhance[1]:
        run_ocr = st.button("Run extraction", type="primary", use_container_width=True)

    # ---------------- Camera path ----------------
    if mode == "📷 Camera capture":
        cam_img = st.camera_input(
            "Point camera at the invoice/form, then click Capture",
            key="camera_input",
        )
        if cam_img is not None:
            source_digest = hashlib.sha256(cam_img.getbuffer()).hexdigest()
            if (
                st.session_state.get("document_digest") != source_digest
                or not st.session_state.file_path
            ):
                ensure_upload_dir()
                cam_name = f"capture_{uuid.uuid4().hex[:8]}.jpg"
                cam_path = str(UPLOAD_DIR / cam_name)
                with open(cam_path, "wb") as f:
                    f.write(cam_img.getbuffer())
                st.session_state.camera_name = cam_name
                st.session_state.camera_path = cam_path
                st.session_state.file_path = cam_path
                st.session_state.document_digest = source_digest
                st.session_state.prepared_image_digest = None
                st.session_state.prepared_image = None
            st.session_state.filename = Path(st.session_state.file_path).name
            _display_staged_image(source_digest, auto_enhance)

    # ---------------- File upload path ----------------
    else:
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
            value=st.session_state.extracted_text,
            height=420,
            label_visibility="collapsed",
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

    with st.expander("Learning from reviewed text"):
        st.caption("Save examples only after checking them against the document.")
        if st.checkbox("I have checked all extracted fields", key="fields_reviewed"):
            if st.button("Save reviewed fields for learning"):
                save_training_pair(
                    st.session_state.current_session_id or new_session_id(),
                    st.session_state.get("ocr_file_path") or st.session_state.file_path, st.session_state.extracted_text,
                    st.session_state.extracted_fields,
                    original_fields=st.session_state.get("original_fields", {}),
                    language=st.session_state.get("ocr_run_language", ""),
                    handwriting=st.session_state.get("ocr_run_handwriting", False),
                )
                result = train_self_learning()
                st.success(f"Reviewed fields saved. {result['rules']} repeated corrections learned.")

        render_block_review()

    # Save session / status controls
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("💾 Save session to database", use_container_width=True):
            sid = save_current_extraction()
            st.session_state.current_session_id = sid
            st.success(f"Session saved: {sid}")
    with col2:
        status_opts = {"Pending": "Pending", "Verified": "Verified", "Rejected": "Rejected"}
        chosen = st.selectbox("Set status", options=list(status_opts.keys()), index=0)
        if st.button("Apply status", use_container_width=True) and st.session_state.current_session_id:
            set_status(st.session_state.current_session_id, chosen, db_path=current_db())
            st.success(f"Status set to {chosen}.")
    with col3:
        if st.button("🗑 Clear current extraction", use_container_width=True):
            reset_extraction_state()
            st.rerun()


def render_block_review() -> None:
    blocks = st.session_state.get("ocr_blocks", [])
    image = st.session_state.get("ocr_image")
    if blocks and image is not None:
        index = st.selectbox(
            "Choose a text block to transcribe", range(len(blocks)),
            format_func=lambda i: f"{i + 1}. {blocks[i]['text'][:65]}",
            key="review_block_index",
        )
        block = blocks[index]
        x0, y0, x1, y1 = map(int, block["bbox"])
        crop = image[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if crop.size:
            st.image(to_pil(crop), caption="Source block")
            transcription = st.text_area(
                "Correct transcription of this block", value=block["text"],
                key=f"transcription_{st.session_state.get('ocr_run_id', '')}_{index}",
            )
            confirmed = st.checkbox("I checked this transcription", key=f"block_reviewed_{st.session_state.get('ocr_run_id', '')}_{index}")
            if st.button("Save transcription for fine tuning", disabled=not confirmed):
                save_reviewed_block(
                    image, block["bbox"], transcription,
                    st.session_state.get("ocr_run_language", ""),
                    st.session_state.get("ocr_run_handwriting", False),
                )
                st.success("Reviewed image and transcription saved.")



def render_writing_review() -> None:
    handwritten = st.session_state.get("ocr_run_handwriting", False)
    st.subheader("Writing Review" if handwritten else "Document Review")
    st.caption(f"Automatically saved to {current_db().name}. Apply changes to update the saved text.")
    image = st.session_state.get("ocr_image")
    if image is None:
        st.info("Extract a handwritten document first.")
        return
    left, right = st.columns(2)
    with left:
        st.image(to_pil(resize_for_display(image)), caption="Source document")
    with right:
        with st.form("writing_review_form"):
            text = st.text_area(
                "Correct the recognized text",
                value=st.session_state.get("reviewed_writing", st.session_state.extracted_text),
                height=420,
            )
            submitted = st.form_submit_button("Apply review", type="primary")
        if submitted:
            st.session_state.reviewed_writing = text
            sid = st.session_state.current_session_id
            if handwritten:
                save_handwriting_detection(
                    sid, st.session_state.get("ocr_filename") or "handwriting",
                    st.session_state.get("ocr_file_path") or "",
                    st.session_state.extracted_text, reviewed_text=text, db_path=current_db(),
                )
            else:
                save_text_document(sid, text, current_db())
            if text.strip():
                h, w = image.shape[:2]
                save_reviewed_block(image, (0, 0, w, h), text, "auto", handwritten)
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
    collection = st.selectbox("Archive", list(DB_FILES), key="archive_collection")
    archive_db = DB_FILES[collection]
    col_search, col_status = st.columns([2, 1])
    with col_search:
        search = st.text_input("Search by session ID, vendor, or filename", placeholder="e.g. INV-AB12CD34")
    with col_status:
        status_filter = st.selectbox(
            "Filter by status",
            options=["All", "Pending", "Verified", "Rejected"],
            index=0,
        )
    status = None if status_filter == "All" else status_filter

    sessions = list_sessions(db_path=archive_db, search=search or None, status=status)
    total = count_sessions(db_path=archive_db, search=search or None, status=status)

    st.caption(f"{total} session(s) found")
    if not sessions:
        st.info("No sessions in the database yet.")
        return

    for s in sessions:
        with st.expander(f"{s['session_id']} — {s['filename']} ({s['status']})", expanded=False):
            st.write(f"**Created:** {s['created_at']}  |  **Updated:** {s['updated_at']}")
            detail = get_session(s["session_id"], db_path=archive_db)
            if detail:
                for f in detail["fields"]:
                    tag = " ✏" if f["is_corrected"] else ""
                    conf = f" (conf {f['confidence']:.2f})" if f['confidence'] else ""
                    st.write(f"{f['name']}{tag}: **{f['value']}**{conf}")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Delete", key=f"del_{s['session_id']}", type="secondary"):
                    delete_session(s["session_id"], db_path=archive_db)
                    st.rerun()


def render_export_tab() -> None:
    st.subheader("Export documents")
    collection = st.selectbox("Export from", list(DB_FILES), key="export_collection")
    sessions = list_sessions(db_path=DB_FILES[collection], limit=10000)
    if not sessions:
        st.info("No sessions to export.")
        return

    st.write(f"{len(sessions)} session(s) available for export.")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("⬇ Export CSV", use_container_width=True):
            path = to_csv(sessions)
            st.success(f"Exported to {path}")
    with col2:
        if st.button("⬇ Export Excel (.xlsx)", use_container_width=True):
            path = to_excel(sessions)
            st.success(f"Exported to {path}")
    with col3:
        if st.button("⬇ Export JSON", use_container_width=True):
            path = to_json(sessions)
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
        if st.button("🔄 Refresh scan of data/raw/", use_container_width=True):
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
        if st.button("Move selected → Test set", use_container_width=True) and selected_ids:
            for iid in selected_ids:
                dataset_manager.move_to_test(iid)
            st.success(f"Moved {len(selected_ids)} item(s) to test set.")
            st.rerun()
    with b2:
        if st.button("Move selected → Raw", use_container_width=True) and selected_ids:
            for iid in selected_ids:
                dataset_manager.move_to_raw(iid)
            st.success(f"Moved {len(selected_ids)} item(s) back to raw.")
            st.rerun()
    with b3:
        tag_new = st.text_input("Add tag to selected", key="ds_tag_input")
        if st.button("Apply tag", use_container_width=True) and selected_ids and tag_new:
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
                use_column_width=True,
            )
        if st.button("Close preview"):
            st.session_state.pop("ds_preview_item", None)
            st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    requested_page = st.session_state.pop("_requested_page", None)
    if requested_page:
        st.session_state["app_page"] = requested_page

    render_header()
    st.divider()


    pages = [
        "Upload & Extract",
        "Review",
        "Database & Search",
        "Export",
        "Datasets",
    ]
    if st.session_state.get("app_page") not in pages:
        st.session_state["app_page"] = pages[0]
    page = st.radio(
        "App page",
        options=pages,
        horizontal=True,
        key="app_page",
        label_visibility="collapsed",
    )

    if page == "Upload & Extract":
        render_upload_tab()
    elif page == "Review":
        render_review()
    elif page == "Database & Search":
        render_database_tab()
    elif page == "Export":
        render_export_tab()
    else:
        render_datasets_tab()

    render_help_panel()



if __name__ == "__main__":
    main()
