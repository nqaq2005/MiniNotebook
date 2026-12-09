from typing import Any

__all__ = ["DriveSync", "SyncReport", "SyncTarget"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.storage import drive_sync

        return getattr(drive_sync, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
