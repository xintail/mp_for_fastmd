#!/usr/bin/env python3
"""Check or synchronize the release overlay with the local ``fastmd`` repository.

The overlay in ``mytest/mixed_precision_release/src`` contains only the files changed for
the mixed-precision release. Protect unknown revisions of the multi-system interfaces
and FIRE implementation unless they are named explicitly.

Examples::

    python sync_to_repo.py                         # report status only
    python sync_to_repo.py --apply                 # sync ordinary overlay files
    python sync_to_repo.py --apply \
        --file src/fastmd/accuracy/mixed_precision.py
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys


PACKAGE = Path(__file__).resolve().parents[1]
BASE_SHA256 = {
    "fastmd/interfaces/multi_system_md.py": "6a02a2f28c4cc54aa0b3f99cf48327a7c361400723a1d8585c1f6d2b4cf2ab6f",
    "fastmd/interfaces/multi_system_relax.py": "e7db3e8d1cbdfb1a826b9c1fbbd73abaaa02c748ed2e612e0b51ab6a4a1b0268",
    "fastmd/execution/system_relax.py": "f1a3405f92205bf163c2d79305ed0a2833adcade50aac7421fee51b14eea0629",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_repo_root() -> Path:
    import os

    candidate = Path(
        os.environ.get("FASTMD_REPO_ROOT")
        or os.environ.get("REPO_ROOT")
        or PACKAGE
    ).resolve()
    for _ in range(8):
        # The overlay itself contains src/fastmd; identify the full repository by the
        # package __init__ and pyproject one level above it.
        if (candidate / "fastmd" / "__init__.py").is_file() and (candidate / "pyproject.toml").is_file():
            return candidate
        if candidate.parent == candidate:
            break
        candidate = candidate.parent
    raise FileNotFoundError("找不到包含 fastmd/__init__.py 和 pyproject.toml 的仓库根；请设置 FASTMD_REPO_ROOT")


def _manifest() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for source in sorted((PACKAGE / "src" / "fastmd").rglob("*.py")):
        relative = source.relative_to(PACKAGE / "src")
        items.append((source, str(relative)))
    allowlist = PACKAGE / "src" / "tools" / "lint_layering_allowlist.txt"
    if allowlist.exists():
        items.append((allowlist, "tools/lint_layering_allowlist.txt"))
    test = PACKAGE / "tests" / "test_mixed_precision.py"
    if test.exists():
        items.append((test, "tests/test_mixed_precision.py"))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=None, help="fastmd 仓库根")
    parser.add_argument("--apply", action="store_true", help="执行复制（默认只检查）")
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        help="只处理指定相对路径（相对 src/ 或 repo，可重复）；显式指定的冲突文件允许覆盖",
    )
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve() if args.repo else _find_repo_root()
    except FileNotFoundError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    items = _manifest()
    requested = {Path(item).as_posix() for item in args.file}
    if requested:
        def matches(source: Path, target: str) -> bool:
            src_rel = source.relative_to(PACKAGE).as_posix()
            src_from_src = (
                source.relative_to(PACKAGE / "src").as_posix()
                if source.is_relative_to(PACKAGE / "src")
                else ""
            )
            return target in requested or src_rel in requested or src_from_src in requested

        items = [(source, target) for source, target in items if matches(source, target)]
        if not items:
            print("[错误] --file 没有匹配到 overlay 文件", file=sys.stderr)
            return 2

    missing: list[tuple[Path, str]] = []
    identical: list[tuple[Path, str]] = []
    different: list[tuple[Path, str]] = []
    for source, target in items:
        dest = repo / target
        if not dest.exists():
            missing.append((source, target))
        elif _sha(source) == _sha(dest):
            identical.append((source, target))
        else:
            different.append((source, target))

    print(f"仓库根: {repo}")
    print(f"overlay 文件: {len(items)} 个（相同 {len(identical)}，缺失 {len(missing)}，不同 {len(different)}）")
    for source, target in missing:
        print(f"  [缺失] {target}")
    for source, target in different:
        print(f"  [不同] {target}  ← 先人工确认仓库侧是否含额外改动")

    if not args.apply:
        return 1 if (different or missing) else 0

    if not requested:
        conflicts = [target for source, target in different
                     if target in BASE_SHA256 and _sha(repo / target) != BASE_SHA256[target]]
        if conflicts:
            print('[停止] 以下文件与已核对的原版不符，本次未写入任何文件：', *conflicts, sep='\n')
            print('请先检查并合并差异，确认要覆盖时用 --file 显式指定。')
            return 1

    for source, target in missing + different:
        dest = repo / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    print(f"[同步] 已复制 {len(missing) + len(different)} 个文件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
