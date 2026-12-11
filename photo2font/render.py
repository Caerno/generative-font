"""Рендер контрольного текста готовым TTF -> PNG (PIL; calt/rand применяются только при libraqm)."""
import sys
from PIL import Image, ImageDraw, ImageFont, features
ttf, out = sys.argv[1], sys.argv[2]
text = sys.argv[3] if len(sys.argv) > 3 else "Съешь же ещё этих мягких французских булок, да выпей чаю.\nжжж ааа ооо — одинаковые буквы подряд"
raqm = features.check("raqm")
f = ImageFont.truetype(ttf, 72)
img = Image.new("RGB", (1800, 120 * (text.count("\n") + 1) + 60), "white"); d = ImageDraw.Draw(img)
kw = {"features": ["calt", "rand"]} if raqm else {}
d.multiline_text((40, 30), text, font=f, fill="black", **kw)
img.save(out); print(out, "raqm:", raqm)
