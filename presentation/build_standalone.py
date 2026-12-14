"""Bundle the slides into ONE html file (CSS, JS and images inlined) that opens offline.

    python presentation/build_standalone.py      # -> presentation/slides.html

Rerun after editing index.html, styles.css or app.js. Only the Google font needs internet;
without it the browser falls back to a system font.
"""
import base64
import re
from pathlib import Path

D = Path(__file__).parent
html = (D / "index.html").read_text()
css = (D / "styles.css").read_text()
js = (D / "app.js").read_text()


def inline_images(text: str) -> str:
    def data_uri(m):
        p = D / m.group(0).lstrip("./")
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
    return re.sub(r"(?:\./)?assets/[\w.-]+\.png", data_uri, text)


html = html.replace('<link rel="stylesheet" href="./styles.css" />', f"<style>\n{inline_images(css)}\n</style>")
html = re.sub(r'<script[^>]*src="\./app\.js"[^>]*></script>',
              lambda _: f"<script>\n{inline_images(js)}\n</script>", html)
assert "styles.css" not in html and 'src="./app.js"' not in html and "assets/" not in html, "something not inlined"
out = D / "slides.html"
out.write_text(html)
print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
