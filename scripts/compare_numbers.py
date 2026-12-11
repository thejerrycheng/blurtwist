"""Compare the LaTeX macros and tables this checkout produced (outputs/numbers) with the paper's
(data/reference_numbers). Comment lines are ignored. Prints MATCH / DIFF per file and every differing macro.

    python scripts/compare_numbers.py [--strict]     # --strict: exit 1 unless every produced file matches
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402


def body(p):
    return [l for l in p.read_text().splitlines() if not l.lstrip().startswith("%")]


def macros(lines):
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", "\n".join(lines), flags=re.M))


def main() -> int:
    n_ok, n_bad, missing = 0, 0, []
    for ref in sorted(config.REF_NUMBERS.glob("*.tex")):
        out = config.NUM / ref.name
        if not out.exists():
            missing.append(ref.name); continue
        a, b = body(out), body(ref)
        if a == b:
            n_ok += 1; print(f"  MATCH  {ref.name}"); continue
        n_bad += 1; print(f"  DIFF   {ref.name}")
        ma, mb = macros(a), macros(b)
        if ma or mb:
            for k in sorted(set(ma) | set(mb)):
                if ma.get(k) != mb.get(k):
                    print(f"           \\{k}: produced {ma.get(k)!r}, paper {mb.get(k)!r}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    print(f"           line {i + 1}: produced {x!r}\n                    paper    {y!r}")
    print(f"{n_ok} match, {n_bad} differ" + (f"; not produced yet: {', '.join(missing)}" if missing else ""))
    return 1 if ("--strict" in sys.argv and (n_bad or missing)) else 0


if __name__ == "__main__":
    sys.exit(main())
