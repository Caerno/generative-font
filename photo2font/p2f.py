"""Фото + известный текст -> глифы -> TTF (прототип п. 4, 09.10.2026).
python p2f.py photo.jpg --text "строка1|строка2" --out out/name  [--gt photo.jpg.gt.json]
Пишет: name.ttf, name.debug.png (сегментация), name.glyphs.json (слои: box, маска-файл, контур)."""
import sys, json, argparse, math, os
import numpy as np, cv2
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
import cuts

# относительные ширины букв (грубо, по печатной кириллице); неизвестные = 1.0
RELW = {**{c: 1.0 for c in "абвгдеёзийклнопрстуфхцчьъэяы"}, "ж": 1.5, "м": 1.35, "ш": 1.5, "щ": 1.6, "ф": 1.3, "ю": 1.4,
        "ы": 1.3, "ъ": 1.1, ",": 0.3, ".": 0.3, "!": 0.35, "?": 0.7, "-": 0.6, ":": 0.3, ";": 0.3}
DESC = set("дзруфцщ,;ДРУФЦЩЧ")      # с нижним выносом: не брать для базовой линии (его заглавные Р У Ф Ц Ч тоже)
XH = set("авеёзиклмнопстхчшщъыьэюя")  # для x-height (без верхних выносов)

def relw(ch):
    c = ch.lower(); w = RELW.get(c, 1.0)
    return w * 1.25 if ch.isupper() else w

# ---------- 1. Чернила ----------
def deskew(g):
    """Угол, при котором проекция строк самая контрастная (−8…8°, шаг 0.5°)."""
    small = cv2.resize(g, None, fx=0.25, fy=0.25)
    inv = 255 - small; best, ba = -1, 0
    h, w = inv.shape
    for a in np.arange(-8, 8.01, 0.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1); r = cv2.warpAffine(inv, M, (w, h))
        v = np.var(r.sum(axis=1))
        if v > best: best, ba = v, a
    return ba

def ink_mask(bgr):
    def prep(g):
        # фон = бумага: закрытие убирает штрихи, медиана сглаживает (медиана одна на плотном тексте = сам текст)
        bg = cv2.medianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))), 51)
        norm = np.clip(cv2.divide(g, bg, scale=255), 0, 255).astype(np.uint8)
        weak = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 18)
        return norm, weak
    def line_mask(norm):
        # линии ищем по мягкому порогу (бледная сетка в выбранном канале рвётся на жёстком)
        loose = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 6)
        loose = cv2.morphologyEx(loose, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        h, w = loose.shape
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 60), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 60)))
        lines = cv2.morphologyEx(loose, cv2.MORPH_OPEN, hk) | cv2.morphologyEx(loose, cv2.MORPH_OPEN, vk)
        return cv2.dilate(lines, np.ones((5, 5), np.uint8))
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ang = deskew(prep(g)[0])   # наклон — по выровненной яркости: на сыром сером тень перевешивает строки (12.10)
    if abs(ang) >= 0.5:
        h, w = g.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1)
        bgr = cv2.warpAffine(bgr, M, (w, h), borderValue=(255, 255, 255)); g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    norm, weak = prep(g); lines = line_mask(norm); grid_share = (lines > 0).mean(); how = "серый канал"; t = 0
    colored = False
    if grid_share > 0.03:   # настоящая клетка даёт 17–18 %, штрихи текста без сетки — до 2 % (12.10)
        # Цветная сетка (11.10, его лист: карандаш бледный, по яркости от синей клетки не отличим ни в сером,
        # ни в синем канале). Отличает цвет: проекция (пиксель − бумага) на хроматическую часть
        # направления (сетка − бумага). Серый карандаш любой силы даёт ≈ 0, синяя линия — большое число.
        paper = np.median(bgr[weak == 0].reshape(-1, 3), axis=0); grid = np.median(bgr[lines > 0].reshape(-1, 3), axis=0)
        d = grid - paper; dc = d - d.mean()
        ink_px = bgr[(weak > 0) & (lines == 0)].reshape(-1, 3)
        ink = np.median(ink_px, axis=0) if len(ink_px) else grid
        di = ink - paper; dci = di - di.mean()
        # цветная сетка = линии по цвету отличаются и от бумаги, и от чернил (12.10: на синтетике без сетки
        # «линиями» были штрихи текста, ветка включалась и крошила буквы)
        if np.linalg.norm(dc) > 8 and np.linalg.norm(dc - dci) > 12:
            colored = True; u = dc / np.linalg.norm(dc)
            feat = ((bgr.astype(np.float32) - paper.astype(np.float32)) @ u.astype(np.float32))
            soft = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 10)
            fv = np.clip(feat[soft > 0] + 64, 0, 255).astype(np.uint8)   # сдвиг, чтобы Отсу работал на uint8
            t, _ = cv2.threshold(fv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU); t -= 64
            clean = ((feat < t) & (soft > 0)).astype(np.uint8) * 255
            clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))   # мостики через линии
            how = f"цвет сетки {grid.astype(int).tolist()} vs бумага {paper.astype(int).tolist()}, порог синевы {t:.0f}"
    if not colored:
        vals = norm[weak > 0]
        t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU) if len(vals) else (0, None)
        strong = ((norm < t) & (weak > 0)).astype(np.uint8) * 255
        if grid_share > 0.03:
            clean = (weak & ~lines) | strong
        else:   # чистая бумага: порог от уровня чернил (1-й перцентиль), не адаптивный — адаптивный с окном 41
                # на штрихе 15 px берёт только кромки, середина штриха уходит в «фон» (12.10, лист 3)
            ink_lvl = float(np.percentile(norm, 1)); t = 255 - 0.45 * (255 - ink_lvl)
            clean = (norm < t).astype(np.uint8) * 255; how += f", порог {t:.0f} (чернила {ink_lvl:.0f})"
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    print(f"наклон {ang:+.1f}°, {how}, доля линий {grid_share*100:.1f}%")
    return clean, norm, lines, ang

# ---------- 2. Компоненты и строки ----------
def stroke_width(mask):
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    v = dt[mask > 0]
    return float(4 * np.median(v)) if len(v) else 3.0   # медиана дистанции ≈ четверть ширины штриха

def components(mask, min_area):
    sw = stroke_width(mask)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
    raw = []
    min_area = max(min_area, int(0.5 * sw * sw))   # крапинки мельче половины квадрата штриха
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area: continue
        raw.append({"id": i, "box": [int(x), int(y), int(x + w), int(y + h)], "area": int(a)})
    if not raw: return lab, raw, sw
    mh = np.median([c["box"][3] - c["box"][1] for c in raw])
    comps, dropped = [], 0
    for c in raw:
        w, h = c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]
        thin_dash = (h < 0.8 * sw and w > 3 * h) or (w < 0.8 * sw and h > 3 * w)   # обрывок линии сетки
        giant = h > 4 * mh or w > 8 * mh                 # целая линия сетки / край листа
        hollow = h > 2 * mh and c['area'] < 0.12 * w * h  # наклонная тонкая линия: пустой бокс
        thin_dash = thin_dash or hollow
        if thin_dash or giant: dropped += 1; continue
        comps.append(c)
    print(f"толщина штриха {sw:.1f}px, компонентов {len(raw)}, отброшено как линии {dropped}")
    return lab, comps, sw

def split_lines(mask, comps):
    """Строки по горизонтальной проекции чернил (сглаженной)."""
    prof = mask.sum(axis=1).astype(float)
    k = max(5, mask.shape[0] // 150)
    prof = np.convolve(prof, np.ones(k) / k, mode="same")
    on = prof > prof.max() * 0.04
    bands, s = [], None
    for y, v in enumerate(on):
        if v and s is None: s = y
        if not v and s is not None: bands.append((s, y)); s = None
    if s is not None: bands.append((s, len(on)))
    # слить полосы ближе, чем треть медианной высоты (точки над буквами, выносы)
    if not bands: return []
    mh = np.median([b - a for a, b in bands])
    merged = [list(bands[0])]
    for a, b in bands[1:]:
        if a - merged[-1][1] < mh * 0.35: merged[-1][1] = b
        else: merged.append([a, b])
    bands = [b for b in merged if b[1] - b[0] > mh * 0.3]
    lines = [[] for _ in bands]; outside = 0
    for c in comps:
        cy = (c["box"][1] + c["box"][3]) / 2
        j = int(np.argmin([abs(cy - (a + b) / 2) for a, b in bands]))
        a, b = bands[j]; m = 0.5 * (b - a)
        if cy < a - m or cy > b + m: outside += 1; continue   # вне полосы строки — мусор
        lines[j].append(c)
    print(f"полос строк {len(bands)}, компонентов вне полос отброшено {outside}")
    for l in lines: l.sort(key=lambda c: c["box"][0])
    return lines

def merge_vertical(comps):
    """Слить компоненты одной буквы: стоящие друг над другом (й, ё, разорванный штрих) и стоящие
    вплотную по горизонтали (зазор < 0.12 медианной высоты: куски карандашной буквы, ы, ю).
    Соседние буквы раздельного письма стоят дальше; слитное письмо этим не склеить и не порвать."""
    out = []
    mh = np.median([c["box"][3] - c["box"][1] for c in comps]) if comps else 0
    for c in comps:
        if out:
            p = out[-1]
            ox = min(p["box"][2], c["box"][2]) - max(p["box"][0], c["box"][0])
            wmin = min(p["box"][2] - p["box"][0], c["box"][2] - c["box"][0])
            gap = ink_gap(p, c) if "ids" in p and "ids" in c else c["box"][0] - p["box"][2]
            small = min(c["area"], p["area"]) < 0.5 * mh * mh   # хотя бы один — кусок, не буква
            vgap = max(c["box"][1] - p["box"][3], p["box"][1] - c["box"][3], 0)
            minor = min(c["area"], p["area"]) < 0.6 * max(c["area"], p["area"])   # деталь к телу, не буква к букве
            if (ox > 0.4 * wmin and vgap < 1.5 * mh and minor) or (gap < 0.1 * mh and small):   # деталь над/под телом: ножка Ф, точка «!» (12.10)
                p["box"] = [min(p["box"][0], c["box"][0]), min(p["box"][1], c["box"][1]),
                            max(p["box"][2], c["box"][2]), max(p["box"][3], c["box"][3])]
                p["ids"] = p.get("ids", [p["id"]]) + [c["id"]]; p["area"] += c["area"]; continue
        out.append(dict(c, ids=c.get("ids", [c["id"]])))
    return out


def typical_height(mask, min_area=6):
    """Медианная высота компонентов (буквы и их куски) — масштаб письма до разрезания на строки."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    hs = [st[i][3] for i in range(1, n) if st[i][4] >= min_area]
    return float(np.median(hs)) if hs else 20.0

def find_bands(mask):
    """Полосы строк по пикам сглаженной горизонтальной проекции; граница = минимум между пиками.
    Работает и когда строки касаются (плотное письмо): порог по нулю там не срабатывает."""
    mh = typical_height(mask)
    prof = mask.sum(axis=1).astype(float)
    # период строк — первый пик автокорреляции проекции за пределами высоты буквы
    x = prof - prof.mean(); ac = np.correlate(x, x, "full")[len(x) - 1:]
    lo = int(1.5 * mh); hi = min(len(ac) - 2, int(len(ac) * 0.5))
    period = None
    if hi > lo + 2:
        seg = ac[lo:hi]; cand = [i for i in range(1, len(seg) - 1) if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]]
        if cand:
            i = max(cand, key=lambda i: seg[i]) if False else cand[int(np.argmax([seg[i] for i in cand]))]
            if seg[i] > 0.1 * ac[0]: period = lo + i
    if period: mh = max(mh, period / 2.5)      # строка выше буквы; сглаживание — от периода
    k = max(5, int(mh))                        # сглаживание ~ высота буквы: один пик на строку
    prof = np.convolve(prof, np.ones(k) / k, mode="same")
    if prof.max() == 0: return []
    cand = [y for y in range(1, len(prof) - 1) if prof[y] >= prof[y - 1] and prof[y] > prof[y + 1] and prof[y] > 0.15 * prof.max()]
    if not cand: return []
    peaks = [cand[0]]                           # пики ближе 1,2 высоты буквы — одна строка
    for y in cand[1:]:
        if y - peaks[-1] < 1.2 * mh:
            if prof[y] > prof[peaks[-1]]: peaks[-1] = y
        else: peaks.append(y)
    cuts = [0] + [int(p0 + np.argmin(prof[p0:p1])) for p0, p1 in zip(peaks, peaks[1:])] + [len(prof)]
    bands = []
    for a, b in zip(cuts, cuts[1:]):
        on = np.where(prof[a:b] > 0.05 * prof[a:b].max())[0] if prof[a:b].max() > 0 else []
        if len(on): bands.append((a + int(on[0]), a + int(on[-1]) + 1))
    return bands

def components_in_bands(mask, bands, min_area):
    """Компоненты ищутся внутри каждой полосы: плотное письмо не склеивается в один блок на лист."""
    sw = stroke_width(mask)
    lab = np.zeros(mask.shape, np.int32); lines = []; next_id = 1; dropped = 0
    min_area = max(min_area, int(0.5 * sw * sw))
    for (a, b) in bands:
        sub = mask[a:b]
        n, l, st, _ = cv2.connectedComponentsWithStats(sub, 8)
        raw = []
        for i in range(1, n):
            x, y, w, h, ar = st[i]
            if ar < min_area: continue
            raw.append({"lid": i, "box": [int(x), int(y + a), int(x + w), int(y + h + a)], "area": int(ar)})
        if not raw: lines.append([]); continue
        mh = np.median([c["box"][3] - c["box"][1] for c in raw]); bh = b - a
        comps = []
        for c in raw:
            w, h = c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]
            thin = (h < 1.0 * sw and w > 4 * h) or (w < 1.0 * sw and h > 4 * w)
            edge = (c["box"][0] < 12 or c["box"][1] < 12 or c["box"][2] > mask.shape[1] - 12 or c["box"][3] > mask.shape[0] - 12) \
                and (h < 0.25 * bh or w < 0.25 * bh)   # кромка кадра: только полоски, буква с отрезанной макушкой остаётся
            bar = w < 2 * sw and h > 3.5 * w and c["area"] > 0.4 * w * h   # прямой столбик = обрывок линии
            thin = thin or edge or bar
            hollow = h > 0.6 * bh and c["area"] < 0.05 * w * h   # явно пустой столб; размашистые «З», «Ч» заполнены на 6–15 %
            giant = w > 3 * bh                                   # шире трёх высот строки — линия, не слово
            if thin or hollow or giant: dropped += 1; continue
            lab[a:b][l == c["lid"]] = next_id; c["id"] = next_id; c["ids"] = [next_id]; next_id += 1
            comps.append(c)
        comps.sort(key=lambda c: c["box"][0]); lines.append(comps)
    print(f"толщина штриха {sw:.1f}px, полос {len(bands)}, компонентов {next_id - 1}, отброшено как линии {dropped}")
    return lab, lines, sw

LAB = {"lab": None}   # карта компонентов для измерения зазоров по чернилам

def ink_gap(a, b):
    """Наименьшее расстояние между чернилами двух блобов (px); по боксам наклонные буквы перекрываются."""
    lab = LAB["lab"]
    if lab is None: return b["box"][0] - a["box"][2]
    x0 = min(a["box"][0], b["box"][0]); y0 = min(a["box"][1], b["box"][1])
    x1 = max(a["box"][2], b["box"][2]); y1 = max(a["box"][3], b["box"][3])
    sub = lab[y0:y1, x0:x1]
    A = np.isin(sub, a["ids"]); B = np.isin(sub, b["ids"])
    if not A.any() or not B.any(): return b["box"][0] - a["box"][2]
    dt = cv2.distanceTransform((~A).astype(np.uint8), cv2.DIST_L2, 3)
    return float(dt[B].min())

def merge_to_count(blobs, n):
    """Раздельное письмо: блобов должно быть не больше букв. Лишние — сначала крошки (< 8 % медианной
    площади) в соседа, потом пары с наименьшим зазором. Слитное письмо (блобов меньше букв) не трогаем."""
    def union(p, c):
        return dict(p, box=[min(p["box"][0], c["box"][0]), min(p["box"][1], c["box"][1]),
                            max(p["box"][2], c["box"][2]), max(p["box"][3], c["box"][3])],
                    ids=p["ids"] + c["ids"], area=p["area"] + c["area"])
    blobs = [dict(b) for b in blobs]
    while len(blobs) > n and len(blobs) > 1:
        med = np.median([b["area"] for b in blobs])
        specks = [i for i, b in enumerate(blobs) if b["area"] < 0.3 * med]
        specks.sort(key=lambda i: blobs[i]["area"])   # самые мелкие первыми
        if specks:
            i = specks[0]
            j = i - 1 if i > 0 and (i == len(blobs) - 1 or blobs[i]["box"][0] - blobs[i-1]["box"][2] <= blobs[i+1]["box"][0] - blobs[i]["box"][2]) else i + 1
            # крошка не на высоте соседа (полоска кромки, пятно под строкой) — выбросить, не клеить
            if blobs[i]["box"][3] < blobs[j]["box"][1] or blobs[i]["box"][1] > blobs[j]["box"][3]:
                del blobs[i]; continue
        else:
            wmed = np.median([b["box"][2] - b["box"][0] for b in blobs])
            def cost(k):   # зазор по чернилам + штраф за ширину: две буквы, касаясь, дают блоб шире полутора медианных
                wm = max(blobs[k]["box"][2], blobs[k + 1]["box"][2]) - min(blobs[k]["box"][0], blobs[k + 1]["box"][0])
                return ink_gap(blobs[k], blobs[k + 1]) + 3 * wmed * max(0.0, (wm - 1.5 * wmed) / wmed)
            gaps = [cost(k) for k in range(len(blobs) - 1)]
            i = int(np.argmin(gaps)); j = i + 1
        a, b = min(i, j), max(i, j)
        blobs[a] = union(blobs[a], blobs[b]); del blobs[b]
    return blobs

# ---------- 3. Выравнивание блобов по известной строке ----------
def align(blobs, chars):
    """DP: k блобов (1..3) -> 1 символ или 1 блоб -> 2 символа. Возвращает список (символ, [блобы])."""
    bw = [b["box"][2] - b["box"][0] for b in blobs]
    units = [relw(c) for c in chars]
    if not bw or not units: return None
    scale = sum(bw) / sum(units)   # px на единицу ширины
    def cost(width, unit_sum):
        e = unit_sum * scale
        return abs(math.log((width + 1) / (e + 1))) ** 2
    INF = float("inf"); nb, nc = len(blobs), len(chars)
    D = [[INF] * (nc + 1) for _ in range(nb + 1)]; P = [[None] * (nc + 1) for _ in range(nb + 1)]
    D[0][0] = 0
    for i in range(nb + 1):
        for j in range(nc + 1):
            if D[i][j] == INF: continue
            for k in (1, 2, 3):          # k блобов -> 1 символ
                if i + k <= nb and j + 1 <= nc:
                    span = blobs[i + k - 1]["box"][2] - blobs[i]["box"][0]
                    c = D[i][j] + cost(span, units[j]) + 0.6 * (k - 1)
                    if c < D[i + k][j + 1]: D[i + k][j + 1] = c; P[i + k][j + 1] = (i, j, "m", k)
            for k in range(2, 9):            # 1 блоб -> k символов (слиплись)
                if i + 1 <= nb and j + k <= nc:
                    c = D[i][j] + cost(bw[i], sum(units[j:j + k])) + 0.5 * (k - 1)
                    if c < D[i + 1][j + k]: D[i + 1][j + k] = c; P[i + 1][j + k] = (i, j, "s", k)
            if j + 1 <= nc:                   # символ без блоба (потерян)
                c = D[i][j] + 2.5
                if c < D[i][j + 1]: D[i][j + 1] = c; P[i][j + 1] = (i, j, "d", 0)
            if i + 1 <= nb:                   # лишний блоб (мусор)
                c = D[i][j] + 2.0
                if c < D[i + 1][j]: D[i + 1][j] = c; P[i + 1][j] = (i, j, "x", 1)
    if D[nb][nc] == INF: return None
    out, i, j = [], nb, nc
    while (i, j) != (0, 0):
        pi, pj, op, k = P[i][j]
        if op == "m": out.append((chars[pj], blobs[pi:i], "m"))
        elif op == "s": out.append((chars[pj:j], blobs[pi:i], "s"))
        elif op == "d": out.append((chars[pj], [], "d"))
        i, j = pi, pj
    return out[::-1], D[nb][nc]

def split_blob(mask, blob, lab, units):
    """Разрезать слипшийся блоб на len(units) кусков: ожидаемые границы по ширинам,
    каждая уточняется к минимуму колоночного профиля чернил в окне ±30 % ширины символа."""
    x0, y0, x1, y1 = blob["box"]
    sub = np.isin(lab[y0:y1, x0:x1], blob["ids"])
    col = sub.sum(axis=0).astype(float)
    W = x1 - x0; tot = sum(units); cuts = []; acc = 0
    for u in units[:-1]:
        acc += u; e = int(W * acc / tot); win = int(W * u / tot * 0.3)
        lo, hi = max(cuts[-1] + 2 if cuts else 1, e - win), min(W - 1, e + win)
        if hi <= lo: cuts.append(min(max(e, 1), W - 1)); continue
        # минимум профиля; при равенстве — ближе к ожидаемому
        seg = col[lo:hi]; cand = np.where(seg == seg.min())[0]
        cuts.append(lo + int(cand[np.argmin(abs(cand + lo - e))]))
    edges = [0] + cuts + [W]
    return [[x0 + edges[i], y0, x0 + edges[i + 1], y1] for i in range(len(units))]

# ---------- 4. Глифы ----------
def grow_glyph(full_mask, m, box, band, mh):
    """Глиф, обрезанный границей полосы (верх «в», точки «ё», хвост «у»): дорастить по полной маске
    геодезической реконструкцией в окне полосы ± 45 % высоты и по ширине бокса ± 0,3 высоты буквы.
    Берутся только пиксели, связанные с уже найденным глифом."""
    a, b = band; pad = int(0.45 * (b - a)); H, W = full_mask.shape
    y0 = max(0, min(box[1], a - pad)); y1 = min(H, max(box[3], b + pad))
    x0 = max(0, box[0] - int(0.3 * mh)); x1 = min(W, box[2] + int(0.3 * mh))
    win = (full_mask[y0:y1, x0:x1] > 0)
    seed = np.zeros_like(win); seed[box[1] - y0:box[3] - y0, box[0] - x0:box[2] - x0] = m > 0
    seed &= win
    k = np.ones((3, 3), np.uint8); cur = seed.astype(np.uint8)
    for _ in range(400):
        nxt = cv2.dilate(cur, k) & win.astype(np.uint8)
        if (nxt == cur).all(): break
        cur = nxt
    ys, xs = np.where(cur > 0)
    if len(xs) == 0: return m, box
    nb = [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max() + 1), int(y0 + ys.max() + 1)]
    return (cur[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8), nb

def glyph_mask(lab, blobs, box):
    if blobs and "mask" in blobs[0]: return blobs[0]["mask"]
    x0, y0, x1, y1 = box
    m = np.isin(lab[y0:y1, x0:x1], [i for b in blobs for i in b["ids"]]).astype(np.uint8) * 255
    return m

def contours_to_pen(pen, mask, ox, oy, scale, baseline, eps):
    k = max(3, int(eps * 1.5)) | 1
    mask = cv2.medianBlur(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), k)   # зерно карандаша
    cs, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None: return 0
    n = 0
    for k, c in enumerate(cs):
        if len(c) < 6: continue
        pts = cv2.approxPolyDP(c, eps, True)[:, 0, :].astype(float)
        if len(pts) < 3: continue
        outer = hier[0][k][3] == -1
        # TrueType: ориентация внешнего по часовой (в y-вверх координатах)
        area = cv2.contourArea(pts.astype(np.float32), oriented=True)
        if (area > 0) != outer: pts = pts[::-1]
        P = [((ox + x) * scale, (baseline - (oy + y)) * scale) for x, y in pts]
        # вершины = off-curve, точки на кривой = середины (квадратичный B-сплайн)
        mid = lambda a, b: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        pen.moveTo(mid(P[-1], P[0]))
        for i in range(len(P)):
            pen.qCurveTo(P[i], mid(P[i], P[(i + 1) % len(P)]))
        pen.closePath(); n += 1
    return n

def build_font(glyphs, family, out):
    """glyphs: {char: [ {mask, ox, oy, baseline, scale} ...]}"""
    UPM = 1000
    order = [".notdef", "space"]; cmap = {0x20: "space"}; glyf = {}; metrics = {"space": (550, 0)}   # пробел ~ x-height
    p = TTGlyphPen(None); p.moveTo((50, 0)); p.lineTo((450, 0)); p.lineTo((450, 700)); p.lineTo((50, 700)); p.closePath()
    glyf[".notdef"] = p.glyph(); metrics[".notdef"] = (500, 0)
    p = TTGlyphPen(None); glyf["space"] = p.glyph()
    fea_rand, fea_fix = [], []
    for ch, inst in glyphs.items():
        base = "uni%04X" % ord(ch); names = []
        for vi, g in enumerate(inst):
            name = base if vi == 0 else f"{base}.a{vi}"
            pen = TTGlyphPen(None)
            n = contours_to_pen(pen, g["mask"], 0, 0, g["scale"], g["baseline_rel"], g["eps"])
            if n == 0: continue
            gl = pen.glyph(); gl.recalcBounds(None) if hasattr(gl, "recalcBounds") else None
            # апрош по нижней части буквы (от 1,1 x-height вниз): длинные верхние штрихи (его «б», Г, Т)
            # нависают над соседом, а не отодвигают его (11.10)
            hm, wm = g["mask"].shape
            if ch.isupper() or ch.isdigit():   # у заглавных тело выше x-height: без верхней четверти (перекладины Б, Г, Т), но ≥ 60 % полной
                top = int(0.25 * hm); floor = 0.6 * wm
            else:
                top = max(0, int(g["baseline_rel"] - 1.1 * (500 / g["scale"]))); floor = 0.3 * wm   # длинный верх «б» нависает над соседом
            low = g["mask"][top:]; cols = np.where(low.any(axis=0))[0] if low.size else []
            w = int(max(floor, (cols.max() + 1) if len(cols) else wm) * g["scale"]); sb = 50
            # сдвинуть на левый апрош
            pen2 = TTGlyphPen(None)
            contours_to_pen(pen2, g["mask"], sb / g["scale"], 0, g["scale"], g["baseline_rel"], g["eps"])
            glyf[name] = pen2.glyph(); metrics[name] = (w + 2 * sb, sb); order.append(name); names.append(name)
        if not names: continue
        cmap[ord(ch)] = names[0]
        if len(names) > 1:
            fea_rand.append(f"sub {names[0]} from [{' '.join(names)}];")
            cyc = names + [names[0]]
            fea_fix += [f"sub {cyc[i]} {cyc[i]}' by {cyc[i+1]};" for i in range(len(names))]
    fb = FontBuilder(UPM, isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf); fb.setupHorizontalMetrics(metrics); fb.setupHorizontalHeader(ascent=900, descent=-300)
    fb.setupNameTable({"familyName": family, "styleName": "Regular"}); fb.setupOS2(sTypoAscender=900, sTypoDescender=-300, usWinAscent=900, usWinDescent=300)
    fb.setupPost()
    if fea_rand:
        fea = "languagesystem DFLT dflt; languagesystem cyrl dflt;\n"
        fea += "lookup R {\n" + "\n".join(fea_rand) + "\n} R;\n"
        fea += "lookup FIX {\n" + "\n".join(fea_fix) + "\n} FIX;\n"
        fea += "feature rand { lookup R; } rand;\nfeature calt { lookup FIX; } calt;\n"
        addOpenTypeFeaturesFromString(fb.font, fea)
    fb.save(out)
    return len(order) - 2, sum(1 for v in glyphs.values() if len(v) > 1)

# ---------- 5. Главное ----------
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("photo", nargs="+"); ap.add_argument("--text", required=True, action="append")
    ap.add_argument("--out", required=True); ap.add_argument("--gt"); ap.add_argument("--family", default="Photo2Font")
    ap.add_argument("--no-align", action="store_true", help="без выравнивания наклона и роста между листами")
    ap.add_argument("--tiles-chars", default="", help="плитки только этих букв")
    ap.add_argument("--box", default="", help="ручная рамка: Т:1:x0,y0,x1,y1;... — буква:лист:бокс в координатах фото листа")
    ap.add_argument("--drop", default="", help="ручной брак: Ч:1,с:0 — буква:лист (после просмотра плиток)")
    ap.add_argument("--cuts", action="store_true", help="границы букв разрезами по известному тексту (cuts.py) вместо склейки блобов")
    a = ap.parse_args()
    glyphs = {}; assigned_all = []; sheets = []
    for si, (photo, text) in enumerate(zip(a.photo, a.text)):
        suffix = "" if si == 0 else f".{si}"
        print(f"=== лист {si}: {photo}")
        bgr = cv2.imread(photo); H, W = bgr.shape[:2]
        mask, norm, lines_m, ang = ink_mask(bgr)
        if abs(ang) >= 0.5:
            M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1); bgr = cv2.warpAffine(bgr, M, (W, H), borderValue=(200, 200, 200))
        bands = find_bands(mask)
        lab, img_lines, sw = components_in_bands(mask, bands, min_area=max(6, (W * H) // 400000))
        LAB["lab"] = lab
        text_lines = [l for l in text.split("|")]
        keep = (lab > 0).astype(np.uint8) * 255; mask = keep   # маска без линий
        print(f"строк в тексте {len(text_lines)}, найдено на фото {len(img_lines)}; компонентов {sum(len(l) for l in img_lines)}")
        if len(img_lines) != len(text_lines):
            print("ОСТАНОВ: число строк не совпало"); dbg = bgr.copy()
            for l in img_lines:
                for c in l: cv2.rectangle(dbg, c["box"][:2], c["box"][2:], (0, 0, 255), 1)
            cv2.imwrite(a.out + f".debug{suffix}.png", dbg); sys.exit(2)
        assigned, dbg = [], bgr.copy()
        per_line = []
        for li, (tl, comps_l) in enumerate(zip(text_lines, img_lines)):
            blobs = merge_vertical(comps_l)
            chars = [c for c in tl if c != " "]
            if a.cuts:
                ba, bb = bands[li]
                segs, diag = cuts.segment_line(mask[ba:bb], chars, relw, sw, y_off=ba)
                if not segs: print(f"строка {li}: разрезы не найдены"); continue
                final = [(ch, [{"box": box, "ids": [], "area": int((m > 0).sum()), "mask": m}], "c") if m is not None else (ch, [], "d") for ch, m, box in segs]
                print(f"строка {li}: разрезы, наклон {diag['slant']:+.1f}°, цена {diag['cost']:.1f}, границы {diag['cuts']}")
                pairs, cost = [], diag["cost"]
            else:
                blobs = merge_to_count(blobs, len(chars))
                res = align(blobs, chars)
                if res is None: print(f"строка {li}: выравнивание не удалось"); continue
                pairs, cost = res
            final = final if a.cuts else []
            for ch, bl, op in pairs:
                if op == "s" and bl:
                    b = bl[0]
                    for c, box in zip(ch, split_blob(mask, b, lab, [relw(c) for c in ch])):
                        final.append((c, [dict(b, box=box)], "s"))
                    continue
                final.append((ch, bl, op))
            bottoms = [max(bl, key=lambda b: b["area"])["box"][3] for ch, bl, op in final if bl and ch.lower() not in DESC and ch.isalpha()]
            heights = [max(b["box"][3] for b in bl) - min(b["box"][1] for b in bl) for ch, bl, op in final if bl and ch in XH]
            baseline = float(np.median(bottoms)) if bottoms else float(np.median([b["box"][3] for b in blobs]))
            per_line.append((li, blobs, chars, cost, final, baseline, heights))
        # x-height — один на лист: медиана по буквам без выносов во всех строках; нет таких — половина высоты блобов
        all_h = [h for pl in per_line for h in pl[6]]
        xh = float(np.median(all_h)) if all_h else 0.5 * float(np.median([b["box"][3] - b["box"][1] for pl in per_line for b in pl[1]]))
        scale = 500.0 / max(xh, 1)
        print(f"x-height листа {xh:.0f}px по {len(all_h)} буквам, масштаб {scale:.2f} ед/px")
        for li, blobs, chars, cost, final, baseline, heights in per_line:
            mh_line = float(np.median([b["box"][3] - b["box"][1] for b in blobs])) if blobs else xh
            print(f"строка {li}: блобов {len(blobs)}, символов {len(chars)}, стоимость {cost:.1f}, baseline y={baseline:.0f}")
            for ch, bl, op in final:
                if not bl: assigned.append({"line": li, "ch": ch, "box": None, "sheet": si}); continue
                box = [min(b["box"][0] for b in bl), min(b["box"][1] for b in bl), max(b["box"][2] for b in bl), max(b["box"][3] for b in bl)]
                m = glyph_mask(lab, bl, box)
                m, box = grow_glyph(mask, m, box, bands[li], mh_line)   # выносные и точки за границей полосы
                glyphs.setdefault(ch, []).append({"mask": m, "scale": scale, "baseline_rel": baseline - box[1], "eps": max(1.0, xh / 40), "box": box, "line": li, "sheet": si})
                assigned.append({"line": li, "ch": ch, "box": box, "op": op, "sheet": si})
                col = (0, 160, 0) if op == "m" else (0, 140, 255)
                cv2.rectangle(dbg, box[:2], box[2:], col, 1); cv2.putText(dbg, ch, (box[0], box[1] - 3), cv2.FONT_HERSHEY_COMPLEX, 0.5, col, 1)
            cv2.line(dbg, (0, int(baseline)), (W, int(baseline)), (200, 200, 0), 1)
        for spec in [b for b in a.box.split(";") if b]:
            ch = spec[0]; rest = spec[2:].split(":")   # первый символ — буква (может быть и «:»), дальше лист:бокс
            if len(rest) != 2: continue
            bsi, coords = rest
            if int(bsi) != si: continue
            x0, y0, x1, y1 = [int(v) for v in coords.split(",")]
            m = mask[y0:y1, x0:x1].copy(); ys, xs = np.where(m > 0)
            if len(xs) == 0: print(f"рамка {ch}: пусто"); continue
            m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; by0 = int(y0 + ys.min())
            cy = (y0 + y1) / 2; li_near = int(np.argmin([abs(cy - (bl)) for (_, _, _, _, _, bl, _) in per_line]))
            baseline = per_line[li_near][5]
            glyphs[ch] = [g for g in glyphs.get(ch, []) if g.get("sheet", 0) != si]
            glyphs[ch].append({"mask": m, "scale": scale, "baseline_rel": baseline - by0, "eps": max(1.0, xh / 40), "box": [int(x0 + xs.min()), int(by0), int(x0 + xs.max() + 1), int(y0 + ys.max() + 1)], "line": int(li_near), "sheet": si, "manual": True})
            print(f"рамка {ch}: лист {si}, {m.shape[1]}×{m.shape[0]} px, базовая линия строки {li_near}")
        cv2.imwrite(a.out + f".debug{suffix}.png", dbg); cv2.imwrite(a.out + f".mask{suffix}.png", mask)
        assigned_all += assigned; sheets.append((xh, sw))
    assigned = assigned_all; xh, sw = sheets[0]
    # Самопроверка глифов (11.10: «ты можешь сам проверять?»): далёкие куски отбрасываются,
    # подозрительные глифы — в отчёт. Прибор, а не глаза по рендеру.
    report = []
    exp_w = {}
    base_w = np.median([g["mask"].shape[1] for inst in glyphs.values() for g in inst if inst and g["box"]]) if glyphs else 1
    for ch, inst in glyphs.items():
        for g in inst:
            m = g["mask"]; n, l, st, _ = cv2.connectedComponentsWithStats(m, 8)
            if n <= 1: report.append(f"{ch}: ПУСТО"); continue
            # кластеры кусков по зазору чернил: главный = самый большой; куски дальше 0,4 x-height — чужие
            areas = [(st[i][4], i) for i in range(1, n)]; main = max(areas)[1]
            keep = np.zeros_like(m); keep[l == main] = 255
            if ch in os.environ.get("P2F_DEBUG_CH", ""):   # диагностика: P2F_DEBUG_CH=ТУ
                _dt = cv2.distanceTransform((keep == 0).astype(np.uint8), cv2.DIST_L2, 3)
                print(f"  [debug {ch}] лист {g.get('sheet', 0)}, кусков {n - 1}, порог {0.4 * sheets[g.get('sheet', 0)][0]:.0f}px, куски:", [(int(ar), round(float(_dt[l == i].min()), 1)) for ar, i in areas if i != main], "маска", m.shape)
            changed = True
            while changed:
                changed = False
                dt = cv2.distanceTransform((keep == 0).astype(np.uint8), cv2.DIST_L2, 3)
                for ar, i in areas:
                    if keep[l == i].any(): continue
                    if dt[l == i].min() < 0.4 * sheets[g.get("sheet", 0)][0]: keep[l == i] = 255; changed = True
            dropped = int((m > 0).sum() - (keep > 0).sum())
            if g.get("manual"): dropped = 0   # ручная рамка: всё внутри — буква, чистильщик не трогает
            if dropped > 0:
                ys, xs = np.where(keep > 0); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                g["baseline_rel"] -= y0; g["mask"] = keep[y0:y1, x0:x1]; g["box"] = [g["box"][0] + int(x0), g["box"][1] + int(y0), g["box"][0] + int(x1), g["box"][1] + int(y1)]
                report.append(f"{ch}: отброшено {dropped} px чужих кусков")
            # связность: мостики между кусками, зазор < 0,12 x-height (толщина — штрих)
            xh_s, sw_s = sheets[g.get("sheet", 0)]
            m2, nb, tot = cuts.restore_glyph(g["mask"], sw_s, (0.7 if (g.get("manual") and ch.isalpha()) else 0.12) * xh_s, 0.12 * xh_s)   # знаки («:») не склеивать   # в ручной рамке длинные мостики только к крупным кускам (ножка Ф), точки не трогать
            if nb: g["mask"] = m2; report.append(f"{ch}: мостиков {nb}, длина {tot:.0f}px")
            w = g["mask"].shape[1]; e = relw(ch) * base_w
            if w > 2.0 * e: report.append(f"{ch}: ШИРОКИЙ {w}px при ожидаемых ~{e:.0f}"); g["wide"] = True
            if w < 0.3 * e: report.append(f"{ch}: УЗКИЙ {w}px при ожидаемых ~{e:.0f}")
    # ворота вариантов (12.10, засвеченные Л М Н на листе 2): экземпляр с чернилами меньше половины
    # лучшего экземпляра той же буквы (площадь в единицах шрифта) — не вариант, а брак; остаётся,
    # только если он единственный
    for spec in [d for d in a.drop.split(",") if ":" in d]:
        parts = spec.split(":"); ch, si = parts[0], int(parts[1]); idx = int(parts[2]) if len(parts) > 2 else None   # буква:лист[:номер на листе]
        if ch not in glyphs: continue
        before = len(glyphs[ch]); kept = []; k = 0
        for g in glyphs[ch]:
            if g.get("sheet", 0) == si:
                if idx is None or k == idx: k += 1; continue
                k += 1
            kept.append(g)
        glyphs[ch] = kept
        if not glyphs[ch]: del glyphs[ch]
        report.append(f"{ch}: ручной брак, лист {si}{'' if idx is None else ' №' + str(idx)} (убрано {before - len(glyphs.get(ch, []))})")
    wide = {(ch, id(g)) for ch, inst in glyphs.items() for g in inst if g.get("wide")}
    for ch, inst in glyphs.items():
        if len(inst) < 2 or any(g.get("manual") for g in inst): continue
        # длина штриха в единицах шрифта: площадь ÷ толщина штриха своего листа × масштаб (толщина карандаша
        # между листами разная, площадь сравнивать нельзя)
        length = [float((g["mask"] > 0).sum()) / max(1.0, sheets[g.get("sheet", 0)][1]) * g["scale"] for g in inst]
        good = [l for g, l in zip(inst, length) if not g.get("wide")]
        best = max(good) if good else max(length)
        keep = [g for g, l in zip(inst, length) if l >= 0.5 * best and not (g.get("wide") and good)]
        if len(keep) < len(inst):
            report.append(f"{ch}: отброшено вариантов {len(inst) - len(keep)} (бледные < 50 % длины штриха лучшего или ШИРОКИЙ при наличии другого)")
            glyphs[ch] = keep
    open(a.out + ".report.txt", "w").write("\n".join(report) + "\n")
    print("самопроверка:", "; ".join(report) if report else "замечаний нет")
    tiles = []
    for ch, inst in sorted(glyphs.items()):
        if a.tiles_chars and ch not in a.tiles_chars: continue
        for g in inst:
            sc = min(90.0 / (500 / g["scale"]), 200.0 / max(1, g["mask"].shape[0]), 185.0 / max(1, g["mask"].shape[1]))   # x-height -> 90 px, но влезть в ячейку
            m = cv2.resize(g["mask"], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            cell = np.full((230, 200), 255, np.uint8); y0 = int(150 - g["baseline_rel"] * sc)
            y0 = max(2, min(y0, 228 - m.shape[0])) if m.shape[0] < 226 else 2   # глиф целиком в ячейке
            sy = max(0, -y0); ys = max(0, y0)
            h, w = m.shape; hh, ww = min(h - sy, 230 - ys), min(w, 190)
            if hh > 0 and ww > 0: cell[ys:ys + hh, 5:5 + ww] = 255 - m[sy:sy + hh, :ww]
            cv2.line(cell, (0, 150), (199, 150), 200, 1); cv2.rectangle(cell, (0, 0), (199, 229), 120, 1)
            cv2.putText(cell, f"{ch} L{g.get('sheet', 0)}", (4, 20), cv2.FONT_HERSHEY_COMPLEX, 0.6, 0, 1)
            tiles.append(cell)
    cols, rows_per = 6, 4
    for k in range(0, len(tiles), cols * rows_per):
        chunk = tiles[k:k + cols * rows_per]; sheet = np.full((rows_per * 230, cols * 200), 255, np.uint8)
        for i, c in enumerate(chunk): sheet[(i // cols) * 230:(i // cols + 1) * 230, (i % cols) * 200:(i % cols + 1) * 200] = c
        cv2.imwrite(a.out + f".tiles{k // (cols * rows_per):02d}.png", sheet)
    print(f"плиток {len(tiles)} в {(len(tiles) + cols * rows_per - 1) // (cols * rows_per)} листах")
    # Выравнивание между листами (12.10, его замечания): наклон — по моментам букв с вертикалями
    # каждого листа, все листы сдвигаются к наклону листа 0 относительно базовой линии; рост —
    # строчные без выносов к x-height 500, заглавные к медиане капителей своего листа; зажим ±20 %.
    import math
    def glyph_angle(m):
        mo = cv2.moments(m, binaryImage=True)
        if mo["mu20"] + mo["mu02"] < 1: return None
        th = 0.5 * math.atan2(2 * mo["mu11"], mo["mu20"] - mo["mu02"])
        return math.degrees(th)   # угол главной оси от оси x (в координатах изображения, y вниз)
    per_sheet = {}
    for ch, inst in glyphs.items():
        if ch.lower() not in "ийлптнш1": continue
        for g in inst:
            gang = glyph_angle(g["mask"])
            if gang is None: continue
            dev = gang + 90 if gang < 0 else gang - 90    # отклонение оси от вертикали; >0 = верх уходит влево? проверяется плитками
            if abs(dev) < 40: per_sheet.setdefault(g.get("sheet", 0), []).append(dev)
    slants = {k: float(np.median(v)) for k, v in per_sheet.items()}
    print("наклон вертикалей по листам (° от вертикали):", {k: round(v, 1) for k, v in slants.items()})
    target = slants.get(0, 0.0)
    cap_h = {}
    for ch, inst in glyphs.items():
        if ch.isupper():
            for g in inst: cap_h.setdefault(g.get("sheet", 0), []).append(g["baseline_rel"] * g["scale"])
    cap_med = {k: float(np.median(v)) for k, v in cap_h.items()}
    for ch, inst in glyphs.items():
        for g in inst:
            si = g.get("sheet", 0); sl = slants.get(si, target)
            if abs(sl - target) >= 1.0 and not a.no_align:
                # сдвиг x' = x + t·(y − baseline): ось вертикали поворачивается на (target − sl)
                t = math.tan(math.radians(sl - target))
                h, w = g["mask"].shape; by = float(g["baseline_rel"])
                shifts = [t * (0 - by), t * (h - by)]; off = -min(shifts)
                M = np.float32([[1, t, -t * by + off], [0, 1, 0]])
                g["mask"] = cv2.warpAffine(g["mask"], M, (int(w + abs(t) * h) + 3, h), flags=cv2.INTER_NEAREST)
                xs = np.where(g["mask"].any(axis=0))[0]
                if len(xs): g["mask"] = g["mask"][:, xs.min():xs.max() + 1]
            if a.no_align: continue
            if ch in XH:
                ys = np.where(g["mask"].any(axis=1))[0]
                if len(ys):
                    body = (g["baseline_rel"] - ys.min()) * g["scale"]
                    g["scale"] *= float(np.clip(500.0 / max(body, 1), 0.8, 1.2))
            elif ch.isupper() and cap_med.get(si, 0) > 0:
                g["scale"] *= float(np.clip(cap_med[si] / max(g["baseline_rel"] * g["scale"], 1), 0.8, 1.2))
    ng, nv = build_font(glyphs, a.family, a.out + ".ttf")
    # атлас: каждая буква (первый экземпляр) в клетке 120 px, базовая линия на 80 px
    cells = []
    for ch, inst in sorted(glyphs.items()):
        g = inst[0]; sc = 70.0 / max(1, 500 / g["scale"])   # x-height -> 70 px
        m = cv2.resize(g["mask"], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        cell = np.full((160, 120), 255, np.uint8); y0 = int(100 - g["baseline_rel"] * sc)
        h, w = m.shape; ys, xs = max(0, y0), 10; sy = max(0, -y0)
        hh, ww = min(h - sy, 160 - ys), min(w, 110)
        if hh > 0 and ww > 0: cell[ys:ys + hh, xs:xs + ww] = 255 - m[sy:sy + hh, :ww]
        cv2.line(cell, (0, 100), (119, 100), 180, 1); cv2.putText(cell, ch, (2, 14), cv2.FONT_HERSHEY_COMPLEX, 0.45, 0, 1)
        cells.append(cell)
    if cells:
        cols = 12; rows = (len(cells) + cols - 1) // cols
        atlas = np.full((rows * 160, cols * 120), 255, np.uint8)
        for i, c in enumerate(cells): atlas[(i // cols) * 160:(i // cols + 1) * 160, (i % cols) * 120:(i % cols + 1) * 120] = c
        cv2.imwrite(a.out + ".atlas.png", atlas)
    # слои на глиф (п. 12): box, маска, контур в файле
    layers = {ch: [{"box": g["box"], "line": g["line"]} for g in inst] for ch, inst in glyphs.items()}
    json.dump({"assigned": assigned, "glyphs": layers}, open(a.out + ".glyphs.json", "w"), ensure_ascii=False)
    print(f"глифов {ng}, букв с вариантами {nv}; буквы: {''.join(sorted(glyphs))}")
    if a.gt:
        gt = json.load(open(a.gt)); ok = tot = 0; bad = []
        if abs(ang) >= 0.5:   # разметка — в исходном кадре, конвейер повернул картинку
            M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1)
            for b in gt["boxes"]:
                l, t, r, bt = b["box"]
                pts = cv2.transform(np.float32([[[l, t], [r, t], [r, bt], [l, bt]]]), M)[0]
                b["box"] = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
        gtl = {}
        for b in gt["boxes"]: gtl.setdefault(b["line"], []).append(b)
        asl = {}
        for b in assigned: asl.setdefault(b["line"], []).append(b)
        for li in gtl:
            g, s = gtl[li], asl.get(li, [])
            for gb, sb in zip(g, s):   # порядок символов одинаков: один и тот же текст
                tot += 1
                if sb["box"] is None: bad.append(gb["ch"]); continue
                l = max(gb["box"][0], sb["box"][0]); t = max(gb["box"][1], sb["box"][1])
                r = min(gb["box"][2], sb["box"][2]); bt = min(gb["box"][3], sb["box"][3])
                inter = max(0, r - l) * max(0, bt - t)
                A = lambda b: (b[2] - b[0]) * (b[3] - b[1])
                iou = inter / (A(gb["box"]) + A(sb["box"]) - inter + 1e-6)
                if iou >= 0.5: ok += 1
                else: bad.append(gb["ch"])
        print(f"GT: верно выделено {ok}/{tot} = {100*ok/max(tot,1):.1f}%  промахи: {''.join(bad)}")

if __name__ == "__main__":
    main()
