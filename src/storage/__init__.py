from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.storage.drive_sync import DriveSync, SyncReport, SyncTarget
    from src.storage.notebook_manager import NotebookManager, NotebookWorkspace, validate_notebook_id

__all__ = [
    "DriveSync",
    "SyncReport",
    "SyncTarget",
    "NotebookManager",
    "NotebookWorkspace",
    "validate_notebook_id",
]


def __getattr__(name: str) -> Any:
    if name in ("DriveSync", "SyncReport", "SyncTarget"):
        from src.storage import drive_sync

        return getattr(drive_sync, name)
    if name in ("NotebookManager", "NotebookWorkspace", "validate_notebook_id"):
        from src.storage import notebook_manager

        return getattr(notebook_manager, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
