"""Совместная сегментация строки по известному тексту (12.10.2026):
границы между буквами — наклонные разрезы с минимумом чернил на пути, число разрезов = число букв − 1,
ширина — слабый сигнал. Затем восстановление целостности глифа: мостики между близкими кусками.
Отвечает на «Т касается У»: разрез проходит через перекладину (цена ~ толщина штриха), а не через тело буквы."""
import numpy as np, cv2, math

def best_slant(mask, lo=-35, hi=10, step=2.5):
    """Наклон письма: сдвиг (shear), при котором колонок без чернил больше всего."""
    small = cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = small.shape; best, ba = -1, 0.0
    for a in np.arange(lo, hi + 0.01, step):
        t = math.tan(math.radians(a)); M = np.float32([[1, t, -t * h / 2], [0, 1, 0]])
        sh = cv2.warpAffine(small, M, (w + int(abs(t) * h) + 2, h))
        prof = (sh > 0).sum(axis=0); score = (prof == 0).sum() + 0.001 * np.var(prof)
        if score > best: best, ba = score, a
    return ba

def sheared_x(x, y, yc, tan_t):
    return x + (y - yc) * tan_t

def segment_line(mask_band, chars, relw, sw, y_off=0, slant=None):
    """mask_band: маска строки (только оставленные компоненты). Возвращает список (ch, маска глифа в
    координатах строки, box [x0,y0,x1,y1] в координатах строки) и диагностику."""
    H, W = mask_band.shape; n = len(chars)
    if slant is None: slant = best_slant(mask_band)
    t = math.tan(math.radians(slant)); yc = H / 2
    ys, xs = np.where(mask_band > 0)
    if len(xs) == 0 or n == 0: return [], {"slant": slant, "cost": None}
    sx = (xs + (ys - yc) * t); x_min, x_max = sx.min(), sx.max()
    off = int(math.floor(x_min)) - 2; Wp = int(math.ceil(x_max)) - off + 3
    prof = np.zeros(Wp); np.add.at(prof, (sx - off).astype(int), 1)
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    units = np.array([relw(c) for c in chars]); scale = (x_max - x_min) / units.sum()
    exp = units * scale
    # DP: D[j][b] — лучшая цена разбить [0..b] на j букв; переходы a->b с ценой ширины и ценой разреза в a
    INF = 1e18; D = np.full((n + 1, Wp), INF); P = np.zeros((n + 1, Wp), dtype=int)
    D[0][0] = 0
    cut_cost = prof / max(sw, 1.0)                 # разрез через чернила: сколько толщин штриха пересекаем
    lam = 1.2                                      # вес ширины (слабый сигнал)
    for j in range(1, n + 1):
        e = exp[j - 1]; wmin, wmax = max(2, int(0.35 * e)), int(2.6 * e)
        prev = D[j - 1]
        for b in range(1, Wp):
            a0, a1 = max(0, b - wmax), b - wmin
            if a1 < a0: continue
            seg = prev[a0:a1 + 1]
            if seg.min() >= INF: continue
            widths = b - np.arange(a0, a1 + 1)
            c = seg + lam * np.log(widths / e) ** 2 + (cut_cost[a0:a1 + 1] if j > 1 else 0)
            k = int(np.argmin(c)); D[j][b] = c[k]; P[j][b] = a0 + k
    b = int(np.argmin(D[n][Wp - 4:]) + Wp - 4)
    if D[n][b] >= INF: return [], {"slant": slant, "cost": None}
    bounds = [b]
    for j in range(n, 0, -1): bounds.append(P[j][bounds[-1]])
    bounds = bounds[::-1]                           # n+1 границ в сдвинутых координатах (относительно off)
    # пиксели -> сегменты
    seg_idx = np.clip(np.searchsorted(np.array(bounds[1:-1]) + off, sx, side="right"), 0, n - 1)
    out = []
    for j, ch in enumerate(chars):
        sel = seg_idx == j
        if not sel.any(): out.append((ch, None, None)); continue
        gy, gx = ys[sel], xs[sel]
        x0, x1, y0, y1 = gx.min(), gx.max() + 1, gy.min(), gy.max() + 1
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); m[gy - y0, gx - x0] = 255
        out.append((ch, m, [int(x0), int(y0 + y_off), int(x1), int(y1 + y_off)]))
    return out, {"slant": slant, "cost": float(D[n][b]), "cuts": [int(c + off) for c in bounds]}

def restore_glyph(m, sw, max_gap, max_gap_small=None):
    """max_gap_small — предел для мелких кусков (< 30 % главного): точки «ё», «й» не тянуть к телу."""
    if max_gap_small is None: max_gap_small = max_gap
    """Мостики между кусками одного глифа: соединить ближайшие точки, если зазор < max_gap.
    Возвращает (маска, число мостиков, суммарная длина)."""
    m = m.copy(); n_b, total = 0, 0.0
    for _ in range(12):
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 2: break
        areas = [(st[i][4], i) for i in range(1, n)]; main = max(areas)[1]
        A = (lab == main).astype(np.uint8)
        dt, idx = cv2.distanceTransformWithLabels(1 - A, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        best = None
        for ar, i in areas:
            if i == main: continue
            pts = np.argwhere(lab == i); d = dt[pts[:, 0], pts[:, 1]]; k = int(np.argmin(d))
            if best is None or d[k] < best[0]: best = (float(d[k]), tuple(pts[k]), i)
        if best is None: break
        limit = max_gap if st[best[2]][4] >= 0.3 * st[main][4] else max_gap_small
        if best[0] >= limit: break
        d, (py, px), i = best
        # ближайшая точка главного куска: по карте меток distanceTransformWithLabels
        lbl = idx[py, px]; ay, ax = np.argwhere((idx == lbl) & (A > 0))[0] if ((idx == lbl) & (A > 0)).any() else (py, px)
        cv2.line(m, (int(px), int(py)), (int(ax), int(ay)), 255, max(1, int(round(sw))))
        n_b += 1; total += d
    return m, n_b, total
