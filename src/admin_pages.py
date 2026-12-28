"""Admin pages for Rysera - Training management and dataset administration."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Optional

import streamlit as st

from src.auth import (
    authenticate,
    change_password,
    clear_session,
    get_current_user,
    init_admin,
    is_admin,
    list_users,
    register_user,
    save_session,
)
from src.training_manager import TrainingManager
from src.dataset_intake import (
    IMPORT_DIR,
    ImportOutcome,
    discover_import_sources,
    import_available_sources,
    import_uploaded_zip,
)
from src.ui_components import button_selector, terminal_output_panel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ADMIN_DIR = DATA_DIR / "admin"
DATASETS_DIR = ADMIN_DIR / "datasets"

# Ensure directories exist
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
ADMIN_DIR.mkdir(parents=True, exist_ok=True)


def _init_training_manager() -> TrainingManager:
    """Get or create training manager in session state."""
    if "training_manager" not in st.session_state:
        st.session_state.training_manager = TrainingManager()
    return st.session_state.training_manager


def _render_import_outcomes(outcomes: list[ImportOutcome]) -> None:
    for outcome in outcomes:
        if outcome.error and not outcome.cleanup_error:
            st.error(f"{outcome.source_name}: {outcome.error}. Source files were kept for retry.")
            continue
        if outcome.cleanup_error:
            st.warning(
                f"{outcome.source_name} was imported, but its source files could not be removed "
                f"from the import folder: {outcome.cleanup_error}"
            )
        elif outcome.skipped:
            st.info(f"{outcome.source_name} was already imported; its source files were removed.")
        elif outcome.training_ready:
            st.success(
                f"Loaded {outcome.source_name}; source files were removed. Prepared data is "
                "available in Model Training."
            )
        else:
            st.warning(
                f"Loaded {outcome.source_name} as source data; source files were removed. "
                "It is not available for training until converted or labeled."
            )

        for destination in outcome.destinations:
            st.caption(str(destination))
        if outcome.training_examples:
            st.caption(f"Reviewed image/text pairs detected: {outcome.training_examples}")


@st.fragment(run_every=1)
def _render_live_training_output(job_id: str) -> None:
    """Refresh one running job's output independently of the whole page."""
    tm = _init_training_manager()
    job = tm.get_job(job_id)
    if job is None:
        st.error("Training job is no longer available.")
        return
    if job.status != "running":
        st.rerun()

    st.caption(f"{job.status.title()}: {job.message}")
    try:
        output = tm.read_job_output(job_id)
    except OSError as exc:
        st.error(f"Could not read the training output: {exc}")
        return
    if output:
        terminal_output_panel(output)
    else:
        st.info("Waiting for training output...")


def render_admin_login() -> bool:
    """Render admin login form inline. Returns True if user is authenticated."""
    from src.auth import _load_users
    users = _load_users()
    is_first_run = len(users) == 0

    st.markdown(
        """
        <div style="text-align: center; padding: 1rem 0;">
            <h1>🔐 Rysera Admin Login</h1>
            <p style="color: #666;">Intelligent Form & Invoice Auditor</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("---")

        if is_first_run:
            st.info("👋 First time setup - Create your admin account")
            with st.form("first_admin_form"):
                new_username = st.text_input("Create admin username", value="admin")
                new_password = st.text_input("Create password", type="password")
                confirm_password = st.text_input("Confirm password", type="password")
                submit = st.form_submit_button(
                    "Create Admin Account & Login", width="stretch"
                )

                if submit:
                    new_username = new_username.strip()
                    if not new_username:
                        st.error("Username is required")
                    elif new_password != confirm_password:
                        st.error("Passwords do not match!")
                    elif len(new_password) < 8:
                        st.error("Password must be at least 8 characters")
                    else:
                        if register_user(new_username, new_password, "admin"):
                            save_session(new_username)
                            st.success(f"Admin account '{new_username}' created!")
                            st.rerun()
                        else:
                            st.error("Username already exists!")
        else:
            st.markdown("### Login")
            with st.form("admin_login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submit = st.form_submit_button("Login", width="stretch")

                if submit:
                    user = authenticate(username, password)
                    if user:
                        save_session(username)
                        st.success(f"Welcome back, {username}!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password")

        st.markdown("---")
        st.caption("Rysera AI - Form & Invoice Auditor")
    return False


def render_admin_page() -> None:
    """Render the main admin page."""
    current_user = get_current_user()

    # If not logged in, show login form
    if not current_user:
        render_admin_login()
        return

    # Check admin access
    if not is_admin(current_user):
        st.error("Admin access required")
        return

    st.title("⚙️ Rysera Admin Panel")
    st.caption(f"Logged in as: **{current_user}**")

    admin_pages = [
        "Dashboard",
        "Dataset Manager",
        "Model Training",
        "User Management",
        "Change Password",
        "Terminal",
    ]
    page = st.session_state.get("admin_page_selection")
    if page not in admin_pages:
        page = admin_pages[0]
        st.session_state["admin_page_selection"] = page

    st.sidebar.title("Admin Menu")
    for index, page_option in enumerate(admin_pages):
        if st.sidebar.button(
            page_option,
            key=f"admin_page_{index}",
            type="primary" if page_option == page else "secondary",
            width="stretch",
        ):
            st.session_state["admin_page_selection"] = page_option
            st.rerun()

    if st.sidebar.button("Logout", width="stretch"):
        clear_session()
        st.session_state["app_page"] = "Upload & Extract"
        st.session_state["main_page_selection"] = "Upload & Extract"
        st.rerun()

    st.divider()

    if page == "Dashboard":
        _render_admin_dashboard()
    elif page == "Dataset Manager":
        _render_dataset_manager()
    elif page == "Model Training":
        _render_model_training()
    elif page == "User Management":
        _render_user_management()
    elif page == "Change Password":
        _render_change_password(current_user)
    elif page == "Terminal":
        _render_terminal()


def _render_admin_dashboard() -> None:
    """Admin dashboard with overview."""
    st.subheader("📊 Admin Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    # Count users
    users = list_users()
    col1.metric("Total Users", len(users))

    # Count training jobs
    tm = _init_training_manager()
    jobs = tm.get_all_jobs()
    col2.metric("Training Jobs", len(jobs))
    completed = sum(1 for j in jobs if j.status == "completed")
    col3.metric("Completed Jobs", completed)
    failed = sum(1 for j in jobs if j.status == "failed")
    col4.metric("Failed Jobs", failed)

    st.divider()

    # Recent jobs
    st.subheader("Recent Training Jobs")
    if jobs:
        for job in jobs[:5]:
            with st.expander(f"{job.name} - {job.status}", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Status:** {job.status}")
                    st.write(f"**Progress:** {int(job.progress * 100)}%")
                    st.write(f"**Created:** {job.created_at[:19]}")
                with col2:
                    st.write(f"**Dataset:** {job.dataset_folder}")
                    if job.model_output:
                        st.write(f"**Model Output:** {job.model_output}")
                    if job.error:
                        st.error(f"Error: {job.error}")
    else:
        st.info("No training jobs yet. Create one in Model Training.")


def _render_dataset_manager() -> None:
    """Dataset manager page."""
    st.subheader("📁 Dataset Manager")

    tm = _init_training_manager()
    st.markdown("### Load from your import folder")
    st.caption(f"Put ZIPs, `.parquet` shards, or dataset folders in `{IMPORT_DIR}`.")
    st.info(
        "Rysera routes reviewed image/text folders to training, converts compatible "
        "Parquet data, and prepares Suchinthana-format CSV + `out/` image folders "
        "directly under `data/self_learning/`. Parquet files need `image` and `text` columns. "
        "Other source folders are kept under `data/raw/`."
    )
    st.caption(
        "After a successful import, its source files are removed from this folder. "
        "Items that fail to import are kept so you can retry."
    )
    previous_outcomes = st.session_state.pop("dataset_import_outcomes", [])
    if previous_outcomes:
        _render_import_outcomes(previous_outcomes)
    previous_output = st.session_state.pop("dataset_import_output", [])
    if previous_output:
        with st.expander("Last dataset import output", expanded=True):
            terminal_output_panel("\n".join(previous_output))

    try:
        import_sources = discover_import_sources(IMPORT_DIR)
    except OSError as exc:
        st.error(f"Could not open the import folder: {exc}")
        import_sources = []

    supported_paths = {path for source in import_sources for path in source.paths}
    try:
        ignored_sources = [
            path.name for path in IMPORT_DIR.iterdir()
            if not path.name.startswith(".") and path not in supported_paths
        ]
    except OSError as exc:
        st.error(f"Could not list the import folder: {exc}")
        ignored_sources = []
    if ignored_sources:
        st.warning(f"Ignored unsupported or symbolic-link items: {', '.join(ignored_sources)}")

    if import_sources:
        for source in import_sources:
            st.write(f"📦 **{source.name}** — {source.kind}")
        if st.button("Load and import datasets", width="stretch"):
            import_output: list[str] = []
            try:
                with st.status("Importing and preparing datasets...", expanded=True) as status:
                    output_placeholder = st.empty()

                    def show_import_line(line: str) -> None:
                        import_output.append(line)
                        with output_placeholder.container():
                            terminal_output_panel("\n".join(import_output[-120:]))

                    try:
                        outcomes = import_available_sources(
                            IMPORT_DIR,
                            on_output=show_import_line,
                        )
                    except (OSError, RuntimeError, ValueError):
                        status.update(label="Dataset import failed", state="error")
                        raise
                    status.update(label="Dataset import finished", state="complete")
            except (OSError, RuntimeError, ValueError) as exc:
                st.session_state["dataset_import_output"] = import_output[-120:]
                st.error(f"Could not load datasets: {exc}")
            else:
                st.session_state["dataset_import_outcomes"] = outcomes
                st.session_state["dataset_import_output"] = import_output[-120:]
                st.rerun()
    else:
        st.info(f"Add ZIP, Parquet, or dataset folders to `{IMPORT_DIR}`, then load them here.")

    st.divider()
    st.markdown("### Or upload one ZIP")

    with st.form("dataset_zip_import"):
        uploaded_zip = st.file_uploader(
            "Choose a dataset ZIP file",
            type=["zip"],
            help="ZIP archives are extracted locally. Existing dataset folders are never overwritten.",
        )
        submit = st.form_submit_button("Import dataset", width="stretch")

        if submit:
            if uploaded_zip is None:
                st.error("Choose a ZIP file first.")
            else:
                try:
                    import_output: list[str] = []
                    with st.status("Importing uploaded dataset...", expanded=True) as status:
                        output_placeholder = st.empty()

                        def show_upload_line(line: str) -> None:
                            import_output.append(line)
                            with output_placeholder.container():
                                terminal_output_panel("\n".join(import_output[-120:]))

                        try:
                            imported = import_uploaded_zip(
                                uploaded_zip,
                                uploaded_zip.name,
                                on_output=show_upload_line,
                            )
                        except (OSError, RuntimeError, ValueError):
                            status.update(label="Upload import failed", state="error")
                            raise
                        status.update(label="Upload import finished", state="complete")
                except (OSError, RuntimeError, ValueError) as exc:
                    st.error(f"Could not import this dataset: {exc}")
                else:
                    if imported.training_ready:
                        st.success(
                            f"Imported {uploaded_zip.name}; prepared data is available "
                            "in Model Training."
                        )
                    else:
                        st.warning(
                            f"Imported {uploaded_zip.name} as source data; it is not "
                            "available for training yet."
                        )
                    for destination in imported.destinations:
                        st.caption(str(destination))
                    if imported.training_examples:
                        st.caption(
                            f"Reviewed image/text pairs detected: {imported.training_examples}"
                        )

    st.divider()
    st.markdown("### Prepared datasets")
    folders = tm.list_dataset_folders()
    if folders:
        for folder in folders:
            st.success(f"**{Path(folder).name}** — ready for Model Training")
            st.caption(folder)
    else:
        st.info("No training-ready datasets found yet. Import a ZIP with reviewed image/text labels.")

    st.markdown("### Source datasets")
    raw_root = DATA_DIR / "raw"
    source_folders = sorted(path for path in raw_root.iterdir() if path.is_dir()) if raw_root.exists() else []
    if source_folders:
        for folder in source_folders:
            st.write(f"📦 **{folder.name}** — needs labels or format preparation")
            st.caption(str(folder))
    else:
        st.caption("No source archives have been imported.")


def _render_model_training() -> None:
    """Model training page."""
    st.subheader("🤖 Model Training")

    tm = _init_training_manager()

    # Create new training job
    st.markdown("### Create New Training Job")
    job_name = st.text_input("Job name", placeholder="e.g., sinhala_invoice_v1")
    folders = tm.list_dataset_folders()
    selected_folder = button_selector(
        "Select dataset folder",
        folders,
        "training_dataset_folder",
        columns=2,
    )
    if not folders:
        st.info("Import a training-ready dataset before starting a job.")
    if st.button(
        "Create & Start Training",
        width="stretch",
        type="primary",
        disabled=not folders,
    ):
        if not job_name:
            st.error("Please enter a job name")
        elif not selected_folder:
            st.error("Please select a dataset folder")
        else:
            job_id = tm.create_job(job_name, selected_folder)
            if tm.start_job(job_id):
                st.success(f"Training job '{job_name}' started!")
                st.rerun()
            else:
                st.error("A training job is already running.")

    st.divider()

    # Training jobs list
    st.markdown("### Training Jobs")
    jobs = tm.get_all_jobs()
    if jobs:
        for job in jobs:
            with st.expander(f"{job.name} - {job.status}", expanded=job.status == "running"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Job ID:** {job.id}")
                    st.write(f"**Status:** {job.status}")
                    st.write(f"**Progress:** {int(job.progress * 100)}%")
                    st.write(f"**Message:** {job.message}")
                    st.write(f"**Dataset:** {job.dataset_folder}")
                with col2:
                    if job.started_at:
                        st.write(f"**Started:** {job.started_at[:19]}")
                    if job.finished_at:
                        st.write(f"**Finished:** {job.finished_at[:19]}")
                    if job.model_output:
                        st.write(f"**Output:** {job.model_output}")
                    if job.error:
                        st.error(f"Error: {job.error}")

                with st.expander("Training output", expanded=job.status == "running"):
                    if job.status == "running":
                        _render_live_training_output(job.id)
                    else:
                        try:
                            output = tm.read_job_output(job.id)
                        except OSError as exc:
                            st.error(f"Could not read the training output: {exc}")
                        else:
                            if output:
                                terminal_output_panel(output)
                            else:
                                st.caption("No training output is available yet.")
                    for log in job.logs[-10:]:
                        st.caption(log)
    else:
        st.info("No training jobs yet. Create one above.")


def _render_user_management() -> None:
    """User management page."""
    st.subheader("👥 User Management")

    users = list_users()
    if users:
        st.markdown("### Registered Users")
        for u in users:
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.write(f"👤 **{u['username']}** ({u['role']})")
            with col2:
                st.write(f"Active: {'Yes' if u['is_active'] else 'No'}")
            with col3:
                st.write(f"Last: {u.get('last_login', 'Never')[:19] if u.get('last_login') else 'Never'}")
    else:
        st.info("No users found.")


def _render_change_password(current_user: str) -> None:
    """Change password page."""
    st.subheader("🔑 Change Password")

    with st.form("change_password_form"):
        old_password = st.text_input("Current Password", type="password")
        new_password = st.text_input("New Password", type="password")
        confirm_password = st.text_input("Confirm New Password", type="password")
        submit = st.form_submit_button("Change Password", width="stretch")

        if submit:
            if not old_password or not new_password:
                st.error("Please fill all fields")
            elif new_password != confirm_password:
                st.error("New passwords do not match")
            elif len(new_password) < 8:
                st.error("Password must be at least 8 characters")
            else:
                if change_password(current_user, old_password, new_password):
                    st.success("Password changed successfully!")
                else:
                    st.error("Current password is incorrect")


def _render_terminal() -> None:
    """Terminal emulator page."""
    st.subheader("🖥️ Admin Terminal")

    st.markdown(
        """
        <div style="background: #000000; color: #00ff00; padding: 1rem; border-radius: 0.5rem; font-family: monospace; font-size: 0.9rem;">
        Rysera Admin Terminal v1.0<br>
        Type commands to manage the system.<br>
        Available commands: ls, pwd, whoami, date, help
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Terminal output
    if "terminal_output" not in st.session_state:
        st.session_state.terminal_output = [
            "Welcome to Rysera Admin Terminal",
            "Type 'help' for available commands",
            "",
        ]

    # Terminal input
    col1, col2 = st.columns([4, 1])
    with col1:
        cmd_input = st.text_input("Command", placeholder="Type command...", key="terminal_input")
    with col2:
        execute_btn = st.button("Run", width="stretch")

    if execute_btn and cmd_input:
        output = _execute_terminal_command(cmd_input)
        st.session_state.terminal_output.append(f"> {cmd_input}")
        st.session_state.terminal_output.append(output)

    # Display terminal output
    st.markdown("### Terminal Output")
    terminal_text = "\n".join(st.session_state.terminal_output[-50:])
    terminal_output_panel(terminal_text)

    if st.button("Clear Terminal"):
        st.session_state.terminal_output = []
        st.rerun()


def _execute_terminal_command(cmd: str) -> str:
    """Execute a terminal command and return output."""
    cmd = cmd.strip().lower()

    if cmd == "help":
        return """Available commands:
  ls       - List files in current directory
  pwd      - Print working directory
  whoami   - Show current user
  date     - Show current date/time
  clear    - Clear terminal
  help     - Show this help"""
    elif cmd == "ls":
        import os
        try:
            items = os.listdir(".")
            return "\n".join(items) if items else "(empty)"
        except Exception as e:
            return f"Error: {e}"
    elif cmd == "pwd":
        import os
        return os.getcwd()
    elif cmd == "whoami":
        from src.auth import get_current_user
        return get_current_user() or "unknown"
    elif cmd == "date":
        from datetime import datetime
        return datetime.utcnow().isoformat()
    elif cmd == "clear":
        st.session_state.terminal_output = []
        return ""
    else:
        return f"Unknown command: {cmd}. Type 'help' for available commands."
