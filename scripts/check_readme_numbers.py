"""
Check that every number quoted in README.md exists in a generated report.

    python scripts/check_readme_numbers.py

The README is written by hand; the reports are written by code. This catches
the README drifting away from what the code actually produces -- for example
after re-running on a different machine, where floating-point details can move
the last decimal of a LightGBM result.

A number passes if it appears in reports/ as a whole number (not inside a
longer one), or if it is a percentage
written with a % sign whose fraction appears there (README "18.45%" <->
report "0.1845"). Plain numbers never match as fractions, otherwise "5.06"
would pass as "0.051". This is a
sanity check, not a proof: it verifies a number exists in the reports, not that
it is quoted in the right place. The marked version-history block is skipped:
it quotes earlier versions' results, sourced from their git tags.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Numbers the README states that are NOT verbatim analysis outputs, each with
# its source. Rounded summaries are declared here rather than passing by luck.
ALLOWED = {
    "374": "raw file size in MB",
    "3.12": "minimum Python version",
    "0.4": "where the cost curve flattens (figures/cost_curve.png)",
    "0.02": "fitted vs Bayes threshold gaps rounded (+0.022 and -0.019, results section 7)",
    "0.61": "lowest within-grade AUC rounded, grades A-F (0.6068)",
    "0.64": "highest within-grade AUC rounded, grades A-F (0.6386)",
}


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    # The version-history block quotes earlier versions' numbers, which live in
    # their git tags rather than in the current reports.
    readme = re.sub(r"<!-- history-start -->.*?<!-- history-end -->", "", readme, flags=re.S)
    reports = "\n".join(p.read_text() for p in (ROOT / "reports").glob("*.md"))
    reports += (ROOT / "reports" / "results.json").read_text()

    def present(text: str) -> bool:
        # Whole-number match: "1.75" must not count as found inside "971.75".
        return re.search(rf"(?<![\d.,]){re.escape(text)}(?!\d)", reports) is not None

    def found(token: str, is_percent: bool) -> bool:
        if token in ALLOWED or present(token):
            return True
        if not is_percent:
            return False
        # Only a number written with % may match its fraction ("18.45%" <-> "0.1845").
        value = float(token.replace(",", "")) / 100
        return any(present(f"{value:.{d}f}") for d in (3, 4))

    # Comma-grouped numbers first ("9,077", "2,381.91"), then decimals, then
    # plain integers of 3+ digits.
    pattern = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{3,}"
    tokens = sorted({(m.group(), readme[m.end():m.end() + 1] == "%")
                     for m in re.finditer(pattern, readme)})
    missing = sorted({t for t, pct in tokens if not found(t, pct)})
    if missing:
        print(f"README quotes {len(missing)} number(s) not found in reports/: {missing}")
        print("Re-run `make analysis` and update the README from reports/results.md.")
        return 1
    print(f"OK: all {len(tokens)} numbers in README.md are present in reports/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())