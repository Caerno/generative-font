"""Синтетическое «фото» рукописного текста с разметкой букв.
Использование: python synth.py <font.ttf> <out.jpg> [--grid] [--persp] [--shadow] [--seed N]
Рядом пишется <out>.gt.json: строки текста и bbox каждого непробельного символа (после искажений)."""
import sys, json, random, argparse
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

TEXT = ["Съешь же ещё этих мягких", "французских булок, да выпей", "чаю. Эй, жлоб! Где туз?",
        "Прячь юных съёмщиц в шкаф."]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("font"); ap.add_argument("out")
    ap.add_argument("--grid", action="store_true"); ap.add_argument("--persp", action="store_true")
    ap.add_argument("--shadow", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=64); ap.add_argument("--lines", type=int, default=4)
    a = ap.parse_args(); random.seed(a.seed); np.random.seed(a.seed)
    W, H = 1600, 1200
    img = Image.new("RGB", (W, H), (245, 242, 232))
    d = ImageDraw.Draw(img)
    if a.grid:
        step = 40
        for x in range(step // 2, W, step): d.line([(x, 0), (x, H)], fill=(170, 190, 220), width=2)
        for y in range(step // 2, H, step): d.line([(0, y), (W, y)], fill=(170, 190, 220), width=2)
    font = ImageFont.truetype(a.font, a.size, layout_engine=ImageFont.Layout.BASIC)
    boxes, lines = [], TEXT[: a.lines]
    y = 160
    for li, line in enumerate(lines):
        x0 = 120
        d.text((x0, y), line, font=font, fill=(25, 25, 40))
        for i, ch in enumerate(line):
            if ch == " ": continue
            px = x0 + d.textlength(line[:i], font=font)
            l, t, r, b = font.getbbox(ch)
            boxes.append({"line": li, "i": i, "ch": ch, "box": [px + l, y + t, px + r, y + b]})
        y += int(a.size * 2.2)
    arr = np.array(img)
    M = None
    if a.persp:
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        j = lambda: random.uniform(-0.06, 0.06)
        dst = np.float32([[W * j(), H * j()], [W + W * j(), H * j()], [W + W * j(), H + H * j()], [W * j(), H + H * j()]])
        M = cv2.getPerspectiveTransform(src, dst)
        arr = cv2.warpPerspective(arr, M, (W, H), borderValue=(200, 200, 200))
        for bx in boxes:
            l, t, r, b = bx["box"]
            pts = cv2.perspectiveTransform(np.float32([[[l, t], [r, t], [r, b], [l, b]]]), M)[0]
            bx["box"] = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
    if a.shadow:
        yy, xx = np.mgrid[0:H, 0:W]
        ramp = 0.55 + 0.45 * (xx / W) ** 1.5 + 0.1 * np.sin(yy / 200.0)
        arr = np.clip(arr * ramp[..., None], 0, 255).astype(np.uint8)
    noise = np.random.normal(0, 4, arr.shape)
    arr = np.clip(arr.astype(float) + noise, 0, 255).astype(np.uint8)
    arr = cv2.GaussianBlur(arr, (3, 3), 0)
    cv2.imwrite(a.out, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump({"lines": lines, "boxes": boxes}, open(a.out + ".gt.json", "w"), ensure_ascii=False, indent=0)
    print(a.out, len(boxes), "boxes")

if __name__ == "__main__":
    main()
