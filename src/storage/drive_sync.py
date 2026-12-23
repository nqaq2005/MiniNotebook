import argparse
import contextlib
import fnmatch
import hashlib
import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config import settings

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDES: tuple[str, ...] = (
    "*.lock",
    ".lock",
    "*.tmp",
    "*.mnsync-tmp",
    ".deleting_*",
    ".deleting_notebooks",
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
    """Represents a logical storage directory or single file mirrored between local disk and Google Drive."""

    name: str
    local_path: Path
    lock: Optional[Any] = None
    is_file: bool = False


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
        self._timer_gen: int = 0
        self._closed: bool = False
        self._pulled = False
        self._pulled_versions: Dict[str, Dict[str, Tuple[int, int, str]]] = {}
        self._synced_local_hashes: Dict[str, Dict[str, str]] = {}

    @staticmethod
    def _default_targets() -> List[SyncTarget]:
        targets = [
            SyncTarget("raw_pdfs", Path(settings.raw_pdf_dir)),
            SyncTarget("parsed_md", Path(settings.parsed_md_dir)),
            SyncTarget("citation_graph", Path(settings.citation_graph_path).parent),
            SyncTarget("lightrag_storage", Path(settings.lightrag_working_dir)),
            SyncTarget("notebooks", Path(settings.data_dir) / "notebooks"),
            SyncTarget("notebooks_registry", Path(settings.data_dir) / "notebooks_registry.json", is_file=True),
        ]
        if settings.drive_sync_include_models:
            targets.append(SyncTarget("models_cache", Path(settings.models_cache_dir)))
        return targets

    @classmethod
    def from_settings(cls) -> Optional["DriveSync"]:
        """Build a DriveSync instance from active `settings`, or None if `drive_sync_dir` is empty."""
        remote_dir = (settings.drive_sync_dir or "").strip()
        if not remote_dir:
            return None

        return cls(
            remote_root=Path(remote_dir),
            targets=cls._default_targets(),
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

    def _iter_target_files(self, target: SyncTarget, root: Path, is_local: bool) -> Tuple[Dict[str, Path], bool]:
        """Return (rel_map, target_available) distinguishing missing dirs from existing empty dirs."""
        if target.is_file:
            fpath = root if is_local else (root / target.local_path.name)
            if fpath.exists() and fpath.is_file():
                return {target.local_path.name: fpath}, True
            parent_ok = fpath.parent.exists() and fpath.parent.is_dir()
            return {}, parent_ok
        if not root.exists() or not root.is_dir():
            return {}, False
        return self._iter_files(root), True

    @staticmethod
    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @classmethod
    def _files_equal_with_hash(
        cls, src: Path, dst: Path
    ) -> Tuple[bool, Optional[str], Optional[str], Optional[int], Optional[int]]:
        """Compare `src` and `dst` in one hash pass per file, returning `(equal, src_sha, dst_sha, dst_size, dst_mtime_ns)`."""
        if not dst.exists() or not dst.is_file():
            return False, None, None, None, None
        s_stat = src.stat()
        d_stat = dst.stat()
        s_sha = cls._file_sha256(src)
        d_sha = cls._file_sha256(dst)
        equal = (
            s_stat.st_size == d_stat.st_size
            and abs(s_stat.st_mtime_ns - d_stat.st_mtime_ns) <= MTIME_TOLERANCE_NS
            and s_sha == d_sha
        )
        return equal, s_sha, d_sha, d_stat.st_size, d_stat.st_mtime_ns

    @classmethod
    def _files_equal(cls, src: Path, dst: Path) -> bool:
        """Return True if `src` and `dst` have identical content/size and mtime within Drive tolerance."""
        return cls._files_equal_with_hash(src, dst)[0]

    @staticmethod
    def _safe_remote_child(remote_dir: Path, rel_str: str) -> Optional[Path]:
        if not rel_str or rel_str.startswith("/") or "\\" in rel_str or "\x00" in rel_str:
            return None
        rel_p = Path(rel_str)
        if rel_p.is_absolute() or any(part in ("", ".", "..") for part in rel_p.parts):
            return None
        try:
            base = remote_dir.resolve()
            cand = (remote_dir / rel_p).resolve()
            if cand != base and cand.is_relative_to(base):
                return cand
        except OSError:
            return None
        return None

    @staticmethod
    def _atomic_copy(src: Path, dst: Path) -> Tuple[int, int, str]:
        """Stream-copy `src` to `dst` via a temp sibling file while computing SHA-256 of the copied bytes."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.mnsync-tmp")
        h = hashlib.sha256()
        try:
            with src.open("rb") as sfh:
                src_st = os.fstat(sfh.fileno())
                with tmp.open("wb") as dfh:
                    for chunk in iter(lambda: sfh.read(65536), b""):
                        h.update(chunk)
                        dfh.write(chunk)
                    dfh.flush()
                    os.fsync(dfh.fileno())
            try:
                os.utime(tmp, ns=(src_st.st_atime_ns, src_st.st_mtime_ns))
            except OSError:
                pass
            os.replace(tmp, dst)
            d_st = dst.stat()
            return src_st.st_size, d_st.st_mtime_ns, h.hexdigest()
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
        except Exception as exc:
            logger.warning("Failed to load DriveSync manifest '%s': %s", path, exc)
            return {}

    def _save_manifest(self, targets_map: Dict[str, List[str]]) -> None:
        self.remote_root.mkdir(parents=True, exist_ok=True)
        payload = {
            "targets": targets_map,
            "updated_at": datetime.now(UTC).isoformat(),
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
            remote_str = str(self.remote_root)
            if remote_str.startswith("/content/drive/") and not Path("/content/drive/MyDrive").exists():
                report.errors.append(f"Google Drive is not mounted: {self.remote_root}")
                return report

            observed_versions: Dict[str, Dict[str, Tuple[int, int, str]]] = {}
            observed_local_hashes: Dict[str, Dict[str, str]] = {}
            for target in self.targets:
                remote_dir = self.remote_root / target.name
                try:
                    with self._target_guard(target):
                        remote_files, _ = self._iter_target_files(target, remote_dir, is_local=False)
                        t_vers: Dict[str, Tuple[int, int, str]] = {}
                        t_lhashes: Dict[str, str] = {}
                        for rel_str, rpath in remote_files.items():
                            try:
                                st = rpath.stat()
                                r_sha = self._file_sha256(rpath)
                                t_vers[rel_str] = (st.st_size, st.st_mtime_ns, r_sha)
                            except OSError:
                                pass
                        observed_versions[target.name] = t_vers
                        if not remote_files:
                            observed_local_hashes[target.name] = t_lhashes
                            continue
                        to_copy: List[tuple] = []
                        for rel_str, rpath in remote_files.items():
                            lpath = target.local_path if target.is_file else (target.local_path / rel_str)
                            try:
                                if not lpath.exists():
                                    to_copy.append((rel_str, rpath, lpath))
                                    continue
                                r_stat = rpath.stat()
                                l_stat = lpath.stat()
                                size_differs = r_stat.st_size != l_stat.st_size
                                remote_newer_strict = r_stat.st_mtime_ns > l_stat.st_mtime_ns + MTIME_TOLERANCE_NS
                                remote_newer = r_stat.st_mtime_ns > l_stat.st_mtime_ns
                                l_sha_now: Optional[str] = None
                                need_copy = (size_differs and remote_newer) or remote_newer_strict
                                if not need_copy and remote_newer:
                                    eq, l_sha_now, _, _, _ = self._files_equal_with_hash(lpath, rpath)
                                    need_copy = not eq
                                if need_copy:
                                    to_copy.append((rel_str, rpath, lpath))
                                else:
                                    t_lhashes[rel_str] = l_sha_now if l_sha_now is not None else self._file_sha256(lpath)
                                    report.skipped += 1
                            except OSError as exc:
                                report.errors.append(f"pull {target.name}/{rel_str}: {exc}")
                        if to_copy:
                            if target.is_file:
                                target.local_path.parent.mkdir(parents=True, exist_ok=True)
                            else:
                                target.local_path.mkdir(parents=True, exist_ok=True)
                            hook_cm = (hooks or {}).get(target.name) or contextlib.nullcontext()
                            with hook_cm:
                                for rel_str, rpath, lpath in to_copy:
                                    try:
                                        c_size, c_mtime_ns, c_sha = self._atomic_copy(rpath, lpath)
                                        try:
                                            r_post = rpath.stat()
                                            remote_mtime_ns = r_post.st_mtime_ns if r_post.st_size == c_size else c_mtime_ns
                                        except OSError:
                                            remote_mtime_ns = c_mtime_ns
                                        t_lhashes[rel_str] = c_sha
                                        t_vers[rel_str] = (c_size, remote_mtime_ns, c_sha)
                                        report.copied += 1
                                    except OSError as exc:
                                        report.errors.append(f"pull {target.name}/{rel_str}: {exc}")
                        observed_local_hashes[target.name] = t_lhashes
                except OSError as exc:
                    report.errors.append(f"pull {target.name}: {exc}")

            if report.ok:
                self._pulled = True
                self._pulled_versions = observed_versions
                self._synced_local_hashes = observed_local_hashes
        return report

    def push(self, allow_delete: bool = False) -> SyncReport:
        """
        Mirror local changes to Google Drive (`remote_root/<target>`) atomically.
        Tracked deletions occur only if `pull()` succeeded in this process or `allow_delete=True`,
        and the local target is available.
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
                        local_files, local_available = self._iter_target_files(target, target.local_path, is_local=True)
                        prev_rels = {
                            str(p)
                            for p in (prev_targets.get(target.name) or [])
                            if isinstance(p, str)
                        }
                        if not local_available:
                            new_targets[target.name] = sorted(prev_rels)
                            if prev_rels:
                                report.errors.append(f"push {target.name}: local target directory is unavailable ({target.local_path}).")
                            continue

                        retained_rels: set[str] = set(local_files.keys())
                        obs_map = self._pulled_versions.setdefault(target.name, {})
                        local_sha_map = self._synced_local_hashes.setdefault(target.name, {})
                        for rel_str, lpath in local_files.items():
                            rpath = remote_dir / rel_str
                            try:
                                eq, l_sha, r_sha, r_size, r_mtime_ns = self._files_equal_with_hash(lpath, rpath)
                                if eq and l_sha is not None and r_sha is not None and r_size is not None and r_mtime_ns is not None:
                                    report.skipped += 1
                                    obs_map[rel_str] = (r_size, r_mtime_ns, r_sha)
                                    local_sha_map[rel_str] = l_sha
                                else:
                                    if self._pulled and r_sha is not None:
                                        obs = obs_map.get(rel_str)
                                        obs_lsha = local_sha_map.get(rel_str)
                                        if obs is not None and obs_lsha is not None:
                                            if r_sha != obs[2] and l_sha == obs_lsha:
                                                report.errors.append(
                                                    f"push {target.name}/{rel_str}: remote file is newer while local copy is unchanged (conflict)."
                                                )
                                                continue
                                    c_size, c_mtime_ns, c_sha = self._atomic_copy(lpath, rpath)
                                    report.copied += 1
                                    obs_map[rel_str] = (c_size, c_mtime_ns, c_sha)
                                    local_sha_map[rel_str] = c_sha
                            except OSError as exc:
                                report.errors.append(f"push {target.name}/{rel_str}: {exc}")

                        missing_tracked = sorted(prev_rels - set(local_files.keys()))
                        if missing_tracked:
                            can_delete = self._pulled or allow_delete
                            if can_delete:
                                observed_map = self._pulled_versions.get(target.name, {})
                                for rel_str in missing_tracked:
                                    rpath = self._safe_remote_child(remote_dir, rel_str)
                                    if rpath is None:
                                        retained_rels.add(rel_str)
                                        report.errors.append(f"delete {target.name}/{rel_str}: invalid manifest path.")
                                        continue
                                    if rpath.exists() and rpath.is_file():
                                        if not allow_delete:
                                            try:
                                                cur_st = rpath.stat()
                                                obs = observed_map.get(rel_str)
                                                if (
                                                    obs is None
                                                    or cur_st.st_size != obs[0]
                                                    or abs(cur_st.st_mtime_ns - obs[1]) > MTIME_TOLERANCE_NS
                                                    or self._file_sha256(rpath) != obs[2]
                                                ):
                                                    retained_rels.add(rel_str)
                                                    report.errors.append(
                                                        f"delete {target.name}/{rel_str}: remote file changed or created since last pull (conflict)."
                                                    )
                                                    continue
                                            except OSError as exc:
                                                retained_rels.add(rel_str)
                                                report.errors.append(f"delete {target.name}/{rel_str}: {exc}")
                                                continue
                                        try:
                                            rpath.unlink()
                                            observed_map.pop(rel_str, None)
                                            local_sha_map.pop(rel_str, None)
                                            report.deleted += 1
                                        except OSError as exc:
                                            retained_rels.add(rel_str)
                                            report.errors.append(f"delete {target.name}/{rel_str}: {exc}")
                            else:
                                # Preserve previous remote entries in manifest when deletion is blocked on a fresh VM
                                retained_rels |= prev_rels
                                report.errors.append(
                                    f"Skipped deleting {len(missing_tracked)} remote file(s) in '{target.name}': "
                                    "pull() has not run in this process (pass allow_delete=True to override)."
                                )
                        new_targets[target.name] = sorted(retained_rels)
                except OSError as exc:
                    report.errors.append(f"push {target.name}: {exc}")

            try:
                self._save_manifest(new_targets)
            except OSError as exc:
                report.errors.append(f"save manifest: {exc}")

        return report

    def _timer_fire(self, gen: Optional[int] = None) -> None:
        with self._lock:
            if self._closed or (gen is not None and self._timer_gen != gen):
                return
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
            if self._closed:
                return
            if self._timer is not None:
                self._timer.cancel()
            self._timer_gen += 1
            gen = self._timer_gen
            timer = threading.Timer(self.debounce_seconds, self._timer_fire, args=(gen,))
            timer.daemon = True
            timer.start()
            self._timer = timer

    def flush(self) -> SyncReport:
        """Cancel any pending debounced push and run `push()` synchronously."""
        with self._lock:
            self._timer_gen += 1
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        return self.push()

    def close(self) -> None:
        """Cancel any pending timer on shutdown."""
        with self._lock:
            self._timer_gen += 1
            self._closed = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def status(self) -> Dict[str, Any]:
        """Return per-target local/remote counts and sync state."""
        with self._lock:
            target_stats: Dict[str, Dict[str, Any]] = {}
            for target in self.targets:
                local_files, _ = self._iter_target_files(target, target.local_path, is_local=True)
                remote_files, _ = self._iter_target_files(target, self.remote_root / target.name, is_local=False)
                target_stats[target.name] = {
                    "local_path": str(target.local_path),
                    "local_files": len(local_files),
                    "remote_files": len(remote_files),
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
        default=argparse.SUPPRESS,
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
    remote_arg = getattr(args, "remote", None)
    if remote_arg:
        sync = DriveSync(
            remote_root=Path(remote_arg),
            targets=DriveSync._default_targets(),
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
