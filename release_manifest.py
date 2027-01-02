"""Write release_manifest.json: the report date plus the hash and size of every published file."""
import hashlib
import json
import os
import shutil
from tempfile import mkdtemp
from pathlib import Path
from datetime import datetime, timezone

RELEASE_MANIFEST_NAME = 'release_manifest.json'
RELEASE_MANIFEST_VERSION = 1


def release_revision(manifest):
    """Content identity. Generation time orders builds without changing identical data."""
    files = sorted((name, entry["sha256"]) for name, entry in manifest["files"].items())
    parts = [manifest.get("schema_version", 1), manifest["report_date"], files,
             manifest.get("model_parameters", {})]
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def install_release(stage, target):
    """Promote an already validated sibling directory, rolling back a failed second rename."""
    stage, target = Path(stage).resolve(), Path(target).absolute()
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError("Release target must be a directory, not a link")
    if not target.exists():
        os.replace(stage, target)
        return
    # Keep a failed rollback outside the temporary stage so recovery is always possible.
    temp = Path(mkdtemp(dir=target.parent, prefix=".release-backup-"))
    backup = temp / "csv"
    try:
        os.replace(target, backup)
        try:
            os.replace(stage, target)
        except BaseException:
            os.replace(backup, target)
            raise
    except BaseException:
        if not backup.exists():
            temp.rmdir()
        raise
    shutil.rmtree(temp)


def write_release_manifest(output_dir, report_date, filenames=None, model_parameters=None, *, paired_returns=None):
    """Write the manifest after every file is written, and return it.

    `filenames` lists the files this run published, so a leftover file is never listed;
    without it, every CSV in the directory is. `model_parameters` holds the fitted model
    coefficients. The file is replaced atomically.
    """
    output = Path(output_dir)
    if filenames is None:
        paths = [p for p in output.glob('*.csv*') if p.name != RELEASE_MANIFEST_NAME]
    else:
        paths = [output / name for name in filenames]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Release files were not written: {', '.join(missing)}")
    files = {}
    for path in sorted(paths):
        files[path.name] = {
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'size_bytes': path.stat().st_size,
        }

    release_date = str(report_date)[:10]
    manifest = {
        'schema_version': RELEASE_MANIFEST_VERSION,
        'release_id': release_date,
        'report_date': release_date,
        'generated_at': datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        'files': files,
    }
    if model_parameters:
        manifest['model_parameters'] = model_parameters
    if paired_returns is not None:
        manifest["paired_returns"] = paired_returns
    if "etf_totals_daily.csv" in files:
        # One published session list drives freshness and gap checks in downstream readers.
        from etf.common import is_us_trading_day
        from datetime import date, timedelta
        end = date.fromisoformat(release_date)
        manifest["etf_sessions"] = [
            day.isoformat() for day in (end - timedelta(days=n) for n in range(45, -1, -1))
            if is_us_trading_day(day)
        ]
    manifest["revision"] = release_revision(manifest)
    target = output / RELEASE_MANIFEST_NAME
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(target)
    return manifest
