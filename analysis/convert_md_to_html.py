"""Convert markdown files in analysis/ to HTML matching the report styling."""

import markdown
from pathlib import Path

STYLE = """\
body { font-family: -apple-system, system-ui, sans-serif; max-width: 900px;
       margin: 0 auto; padding: 20px; background: #fafafa; line-height: 1.6; }
h1 { border-bottom: 2px solid #333; padding-bottom: 10px; }
h2 { color: #2c5282; margin-top: 40px; }
h3 { color: #555; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; }
th, td { padding: 6px 12px; text-align: left; border-bottom: 1px solid #eee; }
th { background: #f7f7f7; font-weight: 600; }
code { background: #eee; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }
blockquote { border-left: 3px solid #2c5282; margin-left: 0; padding-left: 16px;
             color: #555; }
"""

TEMPLATE = """\
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
{style}
</style>
</head>
<body>
{body}
</body>
</html>
"""

MD_EXTENSIONS = ["tables", "fenced_code", "smarty"]

def convert(src: Path, dst: Path, title: str) -> None:
    md_text = src.read_text()
    body = markdown.markdown(md_text, extensions=MD_EXTENSIONS)
    html = TEMPLATE.format(title=title, style=STYLE, body=body)
    dst.write_text(html)
    print(f"  {src} -> {dst}")


def main() -> None:
    analysis = Path(__file__).parent
    reports = analysis / "reports"

    convert(
        analysis / "index.md",
        reports / "index.html",
        "Neural Pathway Analysis — test-fa-7",
    )
    convert(
        analysis / "observations.md",
        reports / "observations.html",
        "Pathway Meaning Observations",
    )
    convert(
        analysis / "blind_rating_instructions.md",
        reports / "blind_rating_instructions.html",
        "Blind Review Rating Instructions",
    )
    convert(
        analysis / "pathway_significance.md",
        reports / "pathway_significance.html",
        "Pathway Significance",
    )


if __name__ == "__main__":
    main()
