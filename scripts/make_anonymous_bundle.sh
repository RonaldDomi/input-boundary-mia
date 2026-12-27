#!/usr/bin/env bash
# Stage a clean, double-blind anonymous code bundle for ICML submission upload.
# Excludes .git/, GEMINI.md, docs/, legacy/, outputs/**/run-*.json (which contain host/user paths),
# checkpoints, raw logprobs, and cluster-specific dispatcher scripts; then verifies ZERO identity leaks.
#
#   bash scripts/make_anonymous_bundle.sh [target_dir]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DEST="${1:-/tmp/codec-ts-anonymous}"
rm -rf "$DEST"
mkdir -p "$DEST"

# Copy active reproducible codebase only
for item in src jobs configs tests metadata pyproject.toml uv.lock Makefile LICENSE; do
  cp -R "$item" "$DEST/$item"
done

# Copy publication figures (paper + repo)
mkdir -p "$DEST/figures"
[ -d figures/paper ] && cp -R figures/paper "$DEST/figures/paper"
[ -d figures/repo ] && cp -R figures/repo "$DEST/figures/repo"

# Copy anonymized README (strip author/institution/internal-cluster header lines)
python3 - "$ROOT/README.md" "$DEST/README.md" << 'PYEOF'
import re, sys
from pathlib import Path
txt = Path(sys.argv[1]).read_text()
txt = re.sub(r"Master's thesis[^\n]*\n", "Official code for *Framing-Locked Memorization in Continuous Foundation Models*.\n", txt)
txt = re.sub(r"- \*\*\[`GEMINI\.md`\][^\n]*\n", "", txt)
txt = re.sub(r"- \*\*\[`docs/[^\n]*\n", "", txt)
txt = re.sub(r"- `docs/`[^\n]*\n", "", txt)
txt = re.sub(r"- `legacy/`[^\n]*\n", "", txt)
txt = re.sub(r"- `scripts/`[^\n]*\n", "", txt)
txt = re.sub(r"submitted via `wrun submit[^\n]*", "executed via bash `jobs/<name>.sh`.", txt)
Path(sys.argv[2]).write_text(txt)
PYEOF

# Remove bytecode caches
find "$DEST" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# Strict double-blind identity leak audit (text files only, word-bounded surname, ignoring public HF "ethz/food101")
LEAKS=$(grep -rnIiE "ronald|rodomi|\bdomi\b|\buzh\b|agentic|coder\.rodomi|/Users/ronald|/home/coder" "$DEST" \
  | grep -v "ethz/food101" || true)

if [ -n "$LEAKS" ]; then
  echo "ERROR: Identity leaks detected in anonymous bundle:"
  echo "$LEAKS"
  exit 1
fi

echo "PASS: Clean anonymous bundle staged at $DEST (0 identity leaks)."
du -sh "$DEST"
