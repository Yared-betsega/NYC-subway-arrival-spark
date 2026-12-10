#!/usr/bin/env bash
# Builds the report as Word and PDF from spark_report.md.
# Needs pandoc and xelatex (with the fvextra package).
set -euo pipefail
cd "$(dirname "$0")"
cp spark_report.md build.md
OUT=../spark_project_report
pandoc build.md -f markdown-auto_identifiers --reference-doc=fordham-reference.docx -o $OUT.docx
pandoc build.md -f markdown-auto_identifiers --pdf-engine=xelatex -H header.tex \
    -V geometry:margin=1in -V fontsize=11pt -V colorlinks -V linkcolor=fordham -V urlcolor=fordham \
    -V monofont=Menlo -o $OUT.pdf
rm build.md
echo "wrote $OUT.docx and $OUT.pdf"
