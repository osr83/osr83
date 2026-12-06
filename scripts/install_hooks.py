"""يثبّت hook محليًّا قبل كل commit يشغّل فاحص الأسرار (scripts/secret_scan.py --staged).

    python scripts/install_hooks.py --dry-run     # يعرض ما سيُكتب وأين، ولا يكتب شيئًا
    python scripts/install_hooks.py               # يثبّت
    python scripts/install_hooks.py --uninstall   # يزيل ما ثبّته هذا السكربت فقط

الـhook يُكتب داخل ‎.git/hooks/‎ على جهازك فقط: مجلد ‎.git‎ لا يُرفع، فكل نسخة من المستودع تثبّته لنفسها.
تُنسخ معه نسخة من الفاحص (btcpro_secret_scan.py) كي يعمل حتى على فرع لا يحوي scripts/secret_scan.py.
لا يستبدل hook موجودًا لم يكتبه هذا السكربت إلا مع ‎--force‎ (وتُحفظ نسخة من القديم بلاحقة ‎.bak‎).
حدود صادقة: ‎git commit --no-verify‎ يتخطى أي hook، والـhook لا يفحص ما رُفع سابقًا. هو حاجز ضد الخطأ لا ضمان.
"""
from __future__ import annotations
import argparse, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKER = "btcpro-secret-scan-hook"
HOOK_NAME = "pre-commit"
SCANNER_COPY = "btcpro_secret_scan.py"


def _sh_quote(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def hook_text(python_exe: str | None = None) -> str:
    """نص الـhook (sh؛ يعمل على Linux/macOS وعلى Windows عبر Git for Windows)."""
    first = (_sh_quote(python_exe.replace("\\", "/")) + " ") if python_exe else ""
    return f"""#!/bin/sh
# {MARKER} v1 — كتبه scripts/install_hooks.py (محلي، غير مرفوع). للإزالة: python scripts/install_hooks.py --uninstall
# يرفض الـcommit إن وُجد في الملفات المجهّزة نص يشبه رمزًا أو كلمة مرور. لا يطبع السر نفسه.
ROOT="$(git rev-parse --show-toplevel)" || exit 1
HOOKS="$(cd "$(dirname "$0")" && pwd)"
SCAN="$ROOT/scripts/secret_scan.py"
[ -f "$SCAN" ] || SCAN="$HOOKS/{SCANNER_COPY}"
if [ ! -f "$SCAN" ]; then
  echo "pre-commit: فاحص الأسرار غير موجود ($SCAN). أعد تشغيل python scripts/install_hooks.py" >&2
  exit 1
fi
for PY in {first}python python3 py; do
  if "$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >/dev/null 2>&1; then
    cd "$ROOT" || exit 1
    exec "$PY" "$SCAN" --staged --quiet
  fi
done
echo "pre-commit: لم أجد Python 3.9+ لتشغيل فاحص الأسرار، فرُفض الـcommit احتياطًا." >&2
exit 1
"""


def hooks_dir(repo: Path) -> Path:
    """مجلد الـhooks الفعلي لهذا المستودع (يحترم core.hooksPath وworktrees)."""
    r = subprocess.run(["git", "rev-parse", "--git-path", "hooks"], cwd=str(repo), capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError("هذا المجلد ليس مستودع git (أو git غير مثبت). الـhook يحتاج نسخة عبر git clone لا ملف ZIP.")
    p = Path(r.stdout.strip())
    return p if p.is_absolute() else (repo / p)


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def install(repo: Path = ROOT, *, dry_run: bool = False, force: bool = False, python_exe: str | None = None, out=print) -> int:
    scanner = ROOT / "scripts" / "secret_scan.py"
    if not scanner.is_file():
        out(f"✗ الفاحص غير موجود: {scanner}"); return 2
    try:
        hdir = hooks_dir(repo)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        out(f"✗ {e}"); return 2
    target, copy = hdir / HOOK_NAME, hdir / SCANNER_COPY
    text = hook_text(python_exe if python_exe is not None else sys.executable)
    if not _inside(hdir, repo) and not force:
        out(f"✗ مجلد الـhooks خارج هذا المستودع ({hdir}) بسبب core.hooksPath، وقد يكون مشتركًا مع مستودعات أخرى.\n"
            "  لم يُكتب شيء. استعمل --force إن كنت تقصد ذلك.")
        return 2
    existing = None
    if target.exists():
        try:
            existing = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            existing = ""
    foreign = existing is not None and MARKER not in existing
    if foreign and not force:
        out(f"✗ يوجد hook آخر في {target} لم يكتبه هذا السكربت. لم يُغيَّر.\n"
            "  أضف إليه يدويًا السطر:  python scripts/secret_scan.py --staged || exit 1\n"
            "  أو استعمل --force لاستبداله (تُحفظ نسخة منه بلاحقة .bak).")
        return 2
    if dry_run:
        out(f"[dry-run] لن يُكتب شيء. الذي كان سيُكتب:\n  {target}\n  {copy}  (نسخة من scripts/secret_scan.py)")
        if foreign:
            out(f"  وتُحفظ نسخة من الـhook الحالي في {target.name}.bak")
        out("----- " + HOOK_NAME + " -----\n" + text.rstrip() + "\n-----")
        return 0
    hdir.mkdir(parents=True, exist_ok=True)
    if foreign:
        shutil.copy2(target, target.with_name(target.name + ".bak"))
        out(f"نُسخ الـhook السابق إلى {target.name}.bak")
    shutil.copyfile(scanner, copy)
    with open(target, "w", encoding="utf-8", newline="\n") as f:      # نهايات أسطر LF حتى على Windows (sh يرفض CRLF)
        f.write(text)
    try:
        os.chmod(target, 0o755)
    except OSError:
        pass
    out(f"✓ ثُبّت الـhook: {target}\n  من الآن يُفحص كل commit قبل قبوله. جرّبه: python scripts/secret_scan.py --all")
    return 0


def uninstall(repo: Path = ROOT, out=print) -> int:
    try:
        hdir = hooks_dir(repo)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        out(f"✗ {e}"); return 2
    target, copy = hdir / HOOK_NAME, hdir / SCANNER_COPY
    if not target.exists():
        out("لا يوجد hook مثبت."); return 0
    if MARKER not in target.read_text(encoding="utf-8", errors="replace"):
        out(f"✗ الـhook الموجود في {target} لم يكتبه هذا السكربت. لم يُحذف."); return 2
    target.unlink()
    if copy.exists():
        copy.unlink()
    out(f"✓ أُزيل الـhook من {hdir}")
    return 0


def main(argv=None, out=print) -> int:
    ap = argparse.ArgumentParser(description="تثبيت hook محلي يفحص الأسرار قبل كل commit")
    ap.add_argument("--dry-run", action="store_true", help="اعرض ما سيُكتب وأين، ولا تكتب شيئًا")
    ap.add_argument("--force", action="store_true", help="استبدل hook موجودًا لم يكتبه هذا السكربت (تُحفظ نسخة .bak)")
    ap.add_argument("--uninstall", action="store_true", help="أزل الـhook الذي ثبّته هذا السكربت")
    ap.add_argument("--repo", default=None, help="مسار مستودع آخر (الافتراضي: هذا المشروع)")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    repo = Path(a.repo).resolve() if a.repo else ROOT
    if a.uninstall:
        return uninstall(repo, out)
    return install(repo, dry_run=a.dry_run, force=a.force, out=out)


if __name__ == "__main__":
    sys.exit(main())
