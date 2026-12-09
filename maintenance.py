"""Disk-usage report and budget enforcement for the bot's generated data.

Why this exists: the research caches and the diagnostic logs are append-only
and nothing ever removed them, so they grew until a single file was 706MB and
GitHub refused the push. The .gitignore now keeps all of it out of Git, but
that only fixes the repo - this keeps the disk itself bounded.

Two things it will NOT do, deliberately:
  - touch anything holding trading history or state (trade_log.json,
    demo_trade_*.json, memory/, *_state.json). Those are the bot's record of
    what it did; coin memory is rebuilt from trade_log.json, so losing it
    loses real information. Only regenerable caches and logs are in scope.
  - delete anything unless asked. The default is a dry run that prints what
    it would remove; pass --apply to actually remove it.

    python maintenance.py            # report + what would be pruned
    python maintenance.py --apply    # actually prune
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MB = 1024 * 1024

# (label, directory, filename suffixes, byte budget). Oldest files go first
# once a group is over budget. Everything here is either a cache that its
# build script rewrites from scratch or a log nothing reads back in-process.
BUDGETS = [
    ("research logs",       "research",  (".log",),                    32 * MB),
    ("research exports",    "research",  (".csv", ".csv.gz"),         256 * MB),
    ("rotated logs (root)", ".",         (".jsonl.1", ".jsonl.1.gz"), 128 * MB),
    ("backups",             "backups",   (),                          128 * MB),
]

# Never prune these, whatever a budget says - they are the trading record.
PROTECTED = (
    "trade_log.json", "trade_stats.json", "trade_journal.json", "active_trades.json",
    "coin_memory.json", "state.json", "real_trading_state.json",
)


def _walk(directory, suffixes):
    """(path, size, mtime) for matching files, newest first."""
    root = os.path.normpath(os.path.join(HERE, directory))
    if not os.path.isdir(root):
        return []
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Git's object store and the virtualenvs are not the bot's data.
        dirnames[:] = [d for d in dirnames
                       if d not in (".git", ".venv", ".venv312", "__pycache__")]
        for name in filenames:
            if name in PROTECTED:
                continue
            if suffixes and not name.endswith(suffixes):
                continue
            path = os.path.normpath(os.path.join(dirpath, name))
            try:
                stat = os.stat(path)
            except OSError:
                continue
            found.append((path, stat.st_size, stat.st_mtime))
    return sorted(found, key=lambda row: row[2], reverse=True)


def enforce(budget, apply_changes):
    """Prune the oldest files in one budget group until it fits. Returns bytes freed."""
    label, directory, suffixes, max_bytes = budget
    files = _walk(directory, suffixes)
    total = sum(size for _path, size, _mtime in files)
    print(f"\n{label:22s} {total / MB:8.1f} MB / {max_bytes / MB:.0f} MB budget"
          f"  ({len(files)} files)")
    if total <= max_bytes:
        print("  within budget")
        return 0

    freed = 0
    for path, size, _mtime in reversed(files):  # oldest first
        if total - freed <= max_bytes:
            break
        freed += size
        rel = os.path.relpath(path, HERE)
        if apply_changes:
            try:
                os.remove(path)
                print(f"  removed  {rel}  ({size / MB:.1f} MB)")
            except OSError as exc:
                print(f"  FAILED   {rel}: {exc}")
                freed -= size
        else:
            print(f"  would remove  {rel}  ({size / MB:.1f} MB)")
    return freed


def report():
    """Largest generated files on disk, so growth is visible before it bites."""
    print("=== largest generated files ===")
    rows = []
    for directory in ("research", "backups", "."):
        rows.extend(_walk(directory, ()))
    seen = set()
    unique = []
    for path, size, mtime in rows:
        if path in seen:
            continue
        seen.add(path)
        unique.append((path, size, mtime))
    for path, size, _mtime in sorted(unique, key=lambda row: row[1], reverse=True)[:12]:
        print(f"  {size / MB:8.1f} MB  {os.path.relpath(path, HERE)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                        help="actually delete; without it nothing is removed")
    args = parser.parse_args()

    report()
    freed = sum(enforce(budget, args.apply) for budget in BUDGETS)

    print()
    if not freed:
        print("everything within budget - nothing to prune")
    elif args.apply:
        print(f"freed {freed / MB:.1f} MB")
    else:
        print(f"would free {freed / MB:.1f} MB - re-run with --apply to do it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
