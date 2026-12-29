"""Shared Streamlit controls."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from html import escape
from typing import TypeVar
from uuid import uuid4

import streamlit as st

Option = TypeVar("Option")


def button_selector(
    label: str,
    options: Sequence[Option],
    key: str,
    *,
    columns: int = 3,
    default: Option | None = None,
    format_func: Callable[[Option], str] | None = None,
) -> Option | None:
    """Render selectable buttons inside borderless containers."""
    if columns < 1:
        raise ValueError("columns must be at least 1.")
    if not options:
        return None

    st.markdown(f"**{label}**")
    selected = st.session_state.get(key)
    if selected not in options:
        selected = default if default in options else options[0]
        st.session_state[key] = selected

    option_columns = st.columns(min(columns, len(options)))
    for index, option in enumerate(options):
        with option_columns[index % len(option_columns)]:
            with st.container(border=False):
                option_label = format_func(option) if format_func else str(option)
                if st.button(
                    option_label,
                    key=f"{key}_option_{index}",
                    type="primary" if option == selected else "secondary",
                    width="stretch",
                ):
                    st.session_state[key] = option
                    st.rerun()

    return selected


def terminal_output_panel(output: str) -> None:
    """Render terminal output in a bounded black-and-green, auto-scrolling panel."""
    safe_output = escape(output)
    panel_id = f"rysera-terminal-{uuid4().hex}"
    st.html(
        f"""
        <style>
        #{panel_id} {{
            box-sizing: border-box;
            height: 320px;
            max-height: 320px;
            overflow-y: auto;
            overflow-wrap: anywhere;
            white-space: pre-wrap;
            padding: 12px;
            background: #000000;
            color: #00ff00;
            border-radius: 12px;
            font: 14px/1.45 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
        #{panel_id}::-webkit-scrollbar {{
            width: 10px;
        }}
        #{panel_id}::-webkit-scrollbar-thumb {{
            background: #00aa00;
        }}
        </style>
        <div id="{panel_id}">{safe_output}</div>
        <script>
        const output = document.getElementById("{panel_id}");
        output.scrollTop = output.scrollHeight;
        </script>
        """,
        unsafe_allow_javascript=True,
    )
