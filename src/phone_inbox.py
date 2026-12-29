"""Read captures produced by the local Rysera Phone Camera receiver."""

from pathlib import Path

INBOX = Path(__file__).resolve().parents[1] / "uploads" / "phone_inbox"


def list_phone_captures(inbox: Path = INBOX) -> list[Path]:
    if not inbox.is_dir():
        return []
    return sorted(
        (p for p in inbox.glob("phone_*.jpg") if p.is_file() and not p.is_symlink()),
        key=lambda p: p.name,
        reverse=True,
    )
