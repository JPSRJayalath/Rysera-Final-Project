"""Custom camera input component with camera selection for Streamlit + PyWebView."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent.parent / "frontend" / "camera_component"
_COMPONENT_DIR.mkdir(parents=True, exist_ok=True)

_camera_component = components.declare_component(
    "camera_component",
    path=str(_COMPONENT_DIR),
)


def camera_input(
    label: str = "Camera capture",
    key: str | None = None,
    default=None,
):
    """Camera input with camera selection.

    Returns a dict with keys:
        - "image": base64 data URL of the captured image (or None)
        - "camera_id": deviceId of the selected camera (or None)
        - "camera_label": human-readable label of the selected camera (or None)
    """
    return _camera_component(
        label=label,
        key=key,
        default=default,
    )
