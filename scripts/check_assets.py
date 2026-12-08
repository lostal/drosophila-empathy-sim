#!/usr/bin/env python3
"""Check Unity asset/meta integrity and missing GUID references.

Usage:
    python scripts/check_assets.py [--assets PATH] [--warn-only]

The script exits with code 1 when an asset referenced by a .meta file is
missing, or when a scene/prefab references a GUID that cannot be resolved.
This catches generated assets such as Geometrien.asset before a clean clone
fails at build time.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

GUID_RE = re.compile(r"^guid:\s*([0-9a-f]{32})", re.MULTILINE)

BUILTIN_PREFIXES = ("0000000000000000",)
SCENE_SUFFIXES = {".unity", ".prefab", ".asset", ".mat", ".anim", ".controller"}

# Template/URP assets that are not part of the pilot. Their package/built-in
# GUIDs are resolved by Unity but not by this lightweight scanner.
IGNORE_REFERENCES = (
    "Empathy_Sim/Assets/Settings/",
    "Empathy_Sim/Assets/TutorialInfo/",
    "Empathy_Sim/Assets/Scenes/SampleScene.unity",
    "Empathy_Sim/Assets/Readme.asset",
)


def read_guid(meta: Path) -> str | None:
    try:
        text = meta.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    match = GUID_RE.search(text)
    return match.group(1) if match else None


def collect_guids(root: Path) -> tuple[dict[str, Path], list[Path]]:
    guids: dict[str, Path] = {}
    metas: list[Path] = []
    if not root.exists():
        return guids, metas
    for meta in root.rglob("*.meta"):
        if not meta.is_file():
            continue
        guids[read_guid(meta) or ""] = meta.with_suffix("")
        metas.append(meta)
    return guids, metas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", default="Empathy_Sim/Assets")
    parser.add_argument("--packages", default="Empathy_Sim/Library/PackageCache")
    parser.add_argument("--warn-only", action="store_true")
    args = parser.parse_args()

    assets = Path(args.assets)
    packages = Path(args.packages)

    asset_guids, asset_metas = collect_guids(assets)
    package_guids, _ = collect_guids(packages)
    known = {**package_guids, **asset_guids}

    missing_assets: list[Path] = []
    for meta in asset_metas:
        target = meta.with_suffix("")
        if not target.exists():
            missing_assets.append(target)

    assets_without_meta: list[Path] = []
    for path in assets.rglob("*"):
        if path.is_file() and path.suffix != ".meta" and not Path(str(path) + ".meta").exists():
            assets_without_meta.append(path)

    missing_refs: list[tuple[Path, int, str]] = []
    for path in assets.rglob("*"):
        if not path.is_file() or path.suffix not in SCENE_SUFFIXES:
            continue
        normalized = str(path).replace("\\", "/")
        if any(normalized.startswith(prefix) for prefix in IGNORE_REFERENCES):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            match = re.search(r"guid:\s*([0-9a-f]{32})", line)
            if not match:
                continue
            guid = match.group(1)
            if guid.startswith(BUILTIN_PREFIXES) or guid in known:
                continue
            missing_refs.append((path, line_no, guid))

    print(f"Assets checked: {assets}")
    print(f"Meta files: {len(asset_metas)}; GUIDs known: {len(known)}")

    if missing_assets:
        print("\nMISSING ASSETS (meta exists, asset file does not):")
        for path in missing_assets:
            print(f"  - {path}")

    if assets_without_meta:
        print("\nASSETS WITHOUT .meta:")
        for path in assets_without_meta:
            print(f"  - {path}")

    if missing_refs:
        print("\nMISSING GUID REFERENCES:")
        for path, line_no, guid in missing_refs:
            print(f"  - {path}:{line_no} -> {guid}")

    failed = bool(missing_assets or assets_without_meta or missing_refs)
    if failed and not args.warn_only:
        print("\nFAIL: fix the missing asset(s) or reference(s) above.")
        return 1

    if failed:
        print("\nWARN: issues found (warn-only mode).")
    else:
        print("\nOK: all asset/meta references resolve.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
