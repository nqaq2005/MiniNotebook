import argparse
import contextlib
import fnmatch
import json
import logging
import os
import shutil
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.config import settings

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDES: tuple[str, ...] = (
    "*.lock",
    ".lock",
    "*.tmp",
    "*.mnsync-tmp",
    "__pycache__",
    "*.pyc",
    ".DS_Store",
)
MTIME_TOLERANCE_NS = 2_000_000_000


def _is_excluded(rel_path: Path, patterns: Sequence[str]) -> bool:
    """Return True if the filename or any path component matches an exclude pattern."""
    name = rel_path.name
    for pat in patterns:
        if fnmatch.fnmatch(name, pat):
            return True
        for part in rel_path.parts:
            if fnmatch.fnmatch(part, pat):
                return True
    return False


@dataclass
class SyncTarget:
    """Represents a logical storage directory mirrored between local disk and Google Drive."""

    name: str
    local_path: Path
    lock: Optional[Any] = None


@dataclass
class SyncReport:
    """Summary of a pull or push synchronization run."""

    copied: int = 0
    deleted: int = 0
    skipped: int = 0
    errors: List[str] = field(default_factory=list)

    def merge(self, other: "SyncReport") -> "SyncReport":
        self.copied += other.copied
        self.deleted += other.deleted
        self.skipped += other.skipped
        self.errors.extend(other.errors)
        return self

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


class DriveSync:
    """
    Safe local-first mirror between fast local storage (Colab VM / host disk)
    and a Google Drive FUSE mount.

    - `pull()` copies newer/missing files from Drive -> local before stores open (never deletes local).
    - `push()` copies changed local files -> Drive atomically and only deletes remote files
      that were tracked in the previous push manifest (when `pull()` ran or `allow_delete=True`).
    """

    MANIFEST_NAME = ".mininotebook_sync_manifest.json"

    def __init__(
        self,
        remote_root: Path,
        targets: List[SyncTarget],
        debounce_seconds: float = 5.0,
        exclude_patterns: Sequence[str] = DEFAULT_EXCLUDES,
    ):
        self.remote_root = Path(remote_root)
        self.targets = list(targets)
        self.debounce_seconds = max(0.01, float(debounce_seconds))
        self.exclude_patterns = tuple(exclude_patterns)
        self._lock = threading.RLock()
        self._timer: Optional[threading.Timer] = None
        self._pulled = False

    @classmethod
    def from_settings(cls) -> Optional["DriveSync"]:
        """Build a DriveSync instance from active `settings`, or None if `drive_sync_dir` is empty."""
        remote_dir = (settings.drive_sync_dir or "").strip()
        if not remote_dir:
            return None

        targets = [
            SyncTarget("raw_pdfs", Path(settings.raw_pdf_dir)),
            SyncTarget("parsed_md", Path(settings.parsed_md_dir)),
            SyncTarget("citation_graph", Path(settings.citation_graph_path).parent),
            SyncTarget("lightrag_storage", Path(settings.lightrag_working_dir)),
            SyncTarget("notebooks", Path(settings.data_dir) / "notebooks"),
        ]
        if settings.drive_sync_include_models:
            targets.append(SyncTarget("models_cache", Path(settings.models_cache_dir)))

        return cls(
            remote_root=Path(remote_dir),
            targets=targets,
            debounce_seconds=settings.drive_sync_debounce_seconds,
        )

    def register_lock(self, target_name: str, lock: Any) -> None:
        """Attach a context-manager lock (e.g., `threading.RLock`) to a named sync target."""
        with self._lock:
            for target in self.targets:
                if target.name == target_name:
                    target.lock = lock
                    return

    def _iter_files(self, root: Path) -> Dict[str, Path]:
        """Map posix relative path -> absolute Path for all non-excluded files under `root`."""
        if not root.exists() or not root.is_dir():
            return {}
        result: Dict[str, Path] = {}
        for item in sorted(root.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(root)
            if _is_excluded(rel, self.exclude_patterns):
                continue
            result[rel.as_posix()] = item
        return result

    @staticmethod
    def _files_equal(src: Path, dst: Path) -> bool:
        """Return True if `src` and `dst` have identical size and mtime within Drive tolerance."""
        if not dst.exists() or not dst.is_file():
            return False
        s_stat = src.stat()
        d_stat = dst.stat()
        if s_stat.st_size != d_stat.st_size:
            return False
        return abs(s_stat.st_mtime_ns - d_stat.st_mtime_ns) <= MTIME_TOLERANCE_NS

    @staticmethod
    def _atomic_copy(src: Path, dst: Path) -> None:
        """Copy `src` to `dst` via a temporary sibling file + `os.replace` (Google Drive FUSE-safe)."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.mnsync-tmp")
        try:
            shutil.copyfile(src, tmp)
            try:
                st = src.stat()
                os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
            except OSError:
                pass
            os.replace(tmp, dst)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise

    @property
    def _manifest_path(self) -> Path:
        return self.remote_root / self.MANIFEST_NAME

    def _load_manifest(self) -> Dict[str, Any]:
        path = self._manifest_path
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save_manifest(self, targets_map: Dict[str, List[str]]) -> None:
        self.remote_root.mkdir(parents=True, exist_ok=True)
        payload = {
            "targets": targets_map,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp = self._manifest_path.with_name(f".{self.MANIFEST_NAME}.mnsync-tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self._manifest_path)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise

    @staticmethod
    def _target_guard(target: SyncTarget) -> Any:
        return target.lock if target.lock is not None else contextlib.nullcontext()

    def pull(self, hooks: Optional[Dict[str, Any]] = None) -> SyncReport:
        """
        Restore newer or missing files from Google Drive (`remote_root/<target>`) into local targets.
        Never deletes local files. Optional `hooks` maps target name -> context manager entered
        while holding the target lock, only when files will actually be copied.
        """
        report = SyncReport()
        with self._lock:
            for target in self.targets:
                remote_dir = self.remote_root / target.name
                try:
                    with self._target_guard(target):
                        remote_files = self._iter_files(remote_dir)
                        if not remote_files:
                            continue
                        to_copy: List[tuple] = []
                        for rel_str, rpath in remote_files.items():
                            lpath = target.local_path / rel_str
                            try:
                                if not lpath.exists():
                                    to_copy.append((rel_str, rpath, lpath))
                                    continue
                                r_stat = rpath.stat()
                                l_stat = lpath.stat()
                                size_differs = r_stat.st_size != l_stat.st_size
                                remote_newer_strict = r_stat.st_mtime_ns > l_stat.st_mtime_ns + MTIME_TOLERANCE_NS
                                remote_newer_for_diff = r_stat.st_mtime_ns > l_stat.st_mtime_ns
                                if (size_differs and remote_newer_for_diff) or remote_newer_strict:
                                    to_copy.append((rel_str, rpath, lpath))
                                else:
                                    report.skipped += 1
                            except OSError as exc:
                                report.errors.append(f"pull {target.name}/{rel_str}: {exc}")
                        if not to_copy:
                            continue
                        target.local_path.mkdir(parents=True, exist_ok=True)
                        hook_cm = (hooks or {}).get(target.name) or contextlib.nullcontext()
                        with hook_cm:
                            for rel_str, rpath, lpath in to_copy:
                                try:
                                    self._atomic_copy(rpath, lpath)
                                    report.copied += 1
                                except OSError as exc:
                                    report.errors.append(f"pull {target.name}/{rel_str}: {exc}")
                except OSError as exc:
                    report.errors.append(f"pull {target.name}: {exc}")

            if report.ok:
                self._pulled = True
        return report

    def push(self, allow_delete: bool = False) -> SyncReport:
        """
        Mirror local changes to Google Drive (`remote_root/<target>`) atomically.
        Tracked deletions occur only if `pull()` succeeded in this process or `allow_delete=True`,
        and the local target is non-empty.
        """
        report = SyncReport()
        with self._lock:
            # Guard against unmounted Colab Google Drive while allowing multi-level nested subdirectories
            remote_str = str(self.remote_root)
            if remote_str.startswith("/content/drive/") and not Path("/content/drive/MyDrive").exists():
                report.errors.append(f"Google Drive is not mounted: {self.remote_root}")
                return report

            try:
                self.remote_root.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                report.errors.append(f"Cannot access Drive directory '{self.remote_root}': {exc}")
                return report

            prev_manifest = self._load_manifest()
            raw_targets = prev_manifest.get("targets")
            prev_targets: Dict[str, Any] = raw_targets if isinstance(raw_targets, dict) else {}
            new_targets: Dict[str, List[str]] = {}

            for target in self.targets:
                remote_dir = self.remote_root / target.name
                try:
                    with self._target_guard(target):
                        local_files = self._iter_files(target.local_path)
                        new_targets[target.name] = sorted(local_files.keys())

                        for rel_str, lpath in local_files.items():
                            rpath = remote_dir / rel_str
                            try:
                                if self._files_equal(lpath, rpath):
                                    report.skipped += 1
                                else:
                                    self._atomic_copy(lpath, rpath)
                                    report.copied += 1
                            except OSError as exc:
                                report.errors.append(f"push {target.name}/{rel_str}: {exc}")

                        prev_rels = {
                            str(p)
                            for p in (prev_targets.get(target.name) or [])
                            if isinstance(p, str)
                        }
                        missing_tracked = sorted(prev_rels - set(local_files.keys()))
                        if missing_tracked:
                            can_delete = self._pulled or allow_delete
                            if can_delete:
                                for rel_str in missing_tracked:
                                    rpath = remote_dir / rel_str
                                    if rpath.exists() and rpath.is_file():
                                        try:
                                            rpath.unlink()
                                            report.deleted += 1
                                        except OSError as exc:
                                            report.errors.append(f"delete {target.name}/{rel_str}: {exc}")
                            else:
                                # Preserve previous remote entries in manifest when deletion is blocked on a fresh VM
                                new_targets[target.name] = sorted(set(new_targets[target.name]) | prev_rels)
                                report.errors.append(
                                    f"Skipped deleting {len(missing_tracked)} remote file(s) in '{target.name}': "
                                    "pull() has not run in this process (pass allow_delete=True to override)."
                                )
                except OSError as exc:
                    report.errors.append(f"push {target.name}: {exc}")

            try:
                self._save_manifest(new_targets)
            except OSError as exc:
                report.errors.append(f"save manifest: {exc}")

        return report

    def _timer_fire(self) -> None:
        with self._lock:
            self._timer = None
        try:
            rep = self.push()
            if rep.errors:
                logger.warning("Scheduled DriveSync push completed with errors: %s", rep.errors)
        except Exception as exc:
            logger.warning("Scheduled DriveSync push failed: %s", exc)

    def schedule_push(self) -> None:
        """Schedule a debounced background `push()` after `debounce_seconds`."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            timer = threading.Timer(self.debounce_seconds, self._timer_fire)
            timer.daemon = True
            timer.start()
            self._timer = timer

    def flush(self) -> SyncReport:
        """Cancel any pending debounced push and run `push()` synchronously."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        return self.push()

    def close(self) -> None:
        """Cancel any pending timer on shutdown."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def status(self) -> Dict[str, Any]:
        """Return per-target local/remote counts and sync state."""
        with self._lock:
            target_stats: Dict[str, Dict[str, Any]] = {}
            for target in self.targets:
                local_count = len(self._iter_files(target.local_path))
                remote_count = len(self._iter_files(self.remote_root / target.name))
                target_stats[target.name] = {
                    "local_path": str(target.local_path),
                    "local_files": local_count,
                    "remote_files": remote_count,
                }
            return {
                "remote_root": str(self.remote_root),
                "pulled": self._pulled,
                "pending": self._timer is not None,
                "targets": target_stats,
            }


def main(argv: Optional[Sequence[str]] = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--remote",
        default=None,
        help="Override DRIVE_SYNC_DIR remote root path",
    )
    parser = argparse.ArgumentParser(
        description="MiniNotebook DriveSync — safe local-first sync with Google Drive",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pull", parents=[common], help="Restore newer/missing files from Drive to local storage")
    push_parser = sub.add_parser("push", parents=[common], help="Backup local storage changes to Drive")
    push_parser.add_argument(
        "--allow-delete",
        action="store_true",
        help="Allow deleting tracked remote files even if pull() was not called in this process",
    )
    sub.add_parser("status", parents=[common], help="Show local vs remote file counts and sync status")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.remote:
        sync = DriveSync(
            remote_root=Path(args.remote),
            targets=[
                SyncTarget("raw_pdfs", Path(settings.raw_pdf_dir)),
                SyncTarget("parsed_md", Path(settings.parsed_md_dir)),
                SyncTarget("citation_graph", Path(settings.citation_graph_path).parent),
                SyncTarget("lightrag_storage", Path(settings.lightrag_working_dir)),
                SyncTarget("notebooks", Path(settings.data_dir) / "notebooks"),
            ]
            + ([SyncTarget("models_cache", Path(settings.models_cache_dir))] if settings.drive_sync_include_models else []),
            debounce_seconds=settings.drive_sync_debounce_seconds,
        )
    else:
        sync = DriveSync.from_settings()

    if sync is None:
        print(json.dumps({"error": "DriveSync is disabled (set DRIVE_SYNC_DIR or pass --remote)."}, indent=2))
        return 1

    if args.command == "pull":
        rep = sync.pull()
        print(json.dumps(asdict(rep), indent=2))
        return 0 if rep.ok else 1

    if args.command == "push":
        rep = sync.push(allow_delete=bool(args.allow_delete))
        print(json.dumps(asdict(rep), indent=2))
        return 0 if rep.ok else 1

    if args.command == "status":
        print(json.dumps(sync.status(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
