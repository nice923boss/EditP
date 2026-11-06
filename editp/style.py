"""Measure how existing text looks inside a line box: colour, ink extent, stroke width, outline, shadow, glow."""
import cv2
import numpy as np

from .geometry import Box, pad_box
from .render import ramp

GLOW_MAX = 14  # px searched outside the strokes
SPLIT_DE = 25  # LAB distance between two colour groups of the ink before they may be separate layers
EXPLAINED = 0.75  # share of the other group the fill's outline or shadow must cover for the split to count
SHADOW_IOU = 0.45  # overlap between the moved front layer and the shadow-coloured pixels behind it
SHADOW_BLURS = (0, 1, 2, 3, 4, 6, 8)  # gaussian sigmas tried for a soft shadow
NO_OUTLINE = {"width": 0, "color": "#000000"}
NO_SHADOW = {"dx": 0, "dy": 0, "color": "#000000", "blur": 0}
GRADIENT_STOPS = 5  # evenly spaced colour stops of a gradient fill
GRADIENT_DE = 15  # LAB distance between the furthest stops below which the fill is one colour
GRADIENT_R2 = 0.5  # share of the stroke colour variance the gradient must explain


def to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(round(c)) for c in rgb)


def text_mask(crop: np.ndarray) -> np.ndarray:
    """2-means in LAB; the cluster owning most of the crop border is background."""
    cv2.setRNGSeed(0)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, _ = cv2.kmeans(lab, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(crop.shape[:2])
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    bg = np.bincount(border, minlength=2).argmax()
    mask = (labels != bg).astype(np.uint8)
    return _drop_specks(mask)


def _drop_specks(mask: np.ndarray) -> np.ndarray:
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 3
    return keep[cc].astype(np.uint8)


def _glow(rgb: np.ndarray, mask: np.ndarray, origin: tuple[int, int], color: np.ndarray) -> tuple[int, float]:
    """Outer glow as (radius px, opacity 3 px outside the strokes); (0, 0) when there is none."""
    h, w = rgb.shape[:2]
    ox, oy = origin
    mh, mw = mask.shape
    big = pad_box([ox, oy, ox + mw, oy + mh], GLOW_MAX + 6, w, h)
    region = rgb[big[1]:big[3], big[0]:big[2]].astype(np.float32)
    ink = np.zeros(region.shape[:2], np.uint8)
    ink[oy - big[1]:oy - big[1] + mh, ox - big[0]:ox - big[0] + mw] = mask
    dist = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 3)
    far = dist > GLOW_MAX
    if far.sum() < 20:
        return 0, 0.0
    bg = np.median(region[far], axis=0)
    axis = color - bg
    denom = float(axis @ axis)
    if denom < 100:  # text colour too close to the background to tell
        return 0, 0.0
    proj = ((region - bg) @ axis) / denom  # 0 = background, 1 = text colour
    prof = [float(np.median(proj[(dist > r - 1) & (dist <= r)])) for r in range(1, GLOW_MAX + 1)]
    strength = prof[2]
    if strength < 0.08:
        return 0, 0.0
    radius = next((r + 1 for r, p in enumerate(prof) if r >= 2 and p < strength * 0.2), None)
    if radius is None:  # never fades out: background shading or a neighbouring line, not a glow
        return 0, 0.0
    return radius, round(min(strength, 1.0), 3)


# ---- outline and shadow --------------------------------------------------------------------------------------
# Layer model (as in a stroked, drop-shadowed text layer): fill, a solid outline band around it, and behind both a
# copy of fill + outline moved by (dx, dy). The ink mask from text_mask can hold the fill together with a dark
# shadow (a white outline then falls on the background side), so its two colour groups are also tried as the fill.

def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _de(lab: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lab - c, axis=-1)


def _background(lab: np.ndarray, ink: np.ndarray, reach: int) -> np.ndarray:
    """Per-pixel background: a plane in x, y fitted to the pixels beyond any outline or shadow of the ink.

    Neighbouring lines often reach into the region, so the fit starts from the most common colour there and
    drops pixels that stick out, rather than trusting a plain least-squares fit.
    """
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    basis = np.stack([np.ones_like(xx), xx / w, yy / h], -1)
    far = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5) > 1.5 * reach + 2
    if far.sum() < 50:
        far = ~ink
    a, y = basis[far], lab[far]
    pred = np.median(y, axis=0)
    for _ in range(3):
        res = np.linalg.norm(y - pred, axis=1)
        keep = res <= max(2.5 * float(np.median(res)), 3.0)
        coef = np.linalg.lstsq(a[keep], y[keep], rcond=None)[0]
        pred = a @ coef
    return basis @ coef


def _core(mask: np.ndarray) -> np.ndarray:
    """Inner half of the strokes, away from anti-aliased edges."""
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    inner = dt[dt > 0]
    return (dt > 0) & (dt >= np.percentile(inner, 50))


def _split(lab: np.ndarray, ink: np.ndarray) -> list[np.ndarray]:
    """The ink's two colour groups when they are far apart (fill and dark shadow, fill and outline); else []."""
    px = lab[ink].astype(np.float32)
    if len(px) < 50:
        return []
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(px, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    if np.linalg.norm(centers[0] - centers[1]) < SPLIT_DE:
        return []
    groups = []
    for k in (0, 1):
        g = np.zeros_like(ink)
        g[ink] = labels.ravel() == k
        groups.append(_drop_specks(g).astype(bool))
    return groups if min(g.sum() for g in groups) >= 0.05 * len(px) else []


def _enclosed(lab: np.ndarray, bg: np.ndarray, ink: np.ndarray) -> list[np.ndarray]:
    """Non-background pixels the ink surrounds: the fill when text_mask caught only its outline; else []."""
    _, cc = cv2.connectedComponents((~ink).astype(np.uint8), connectivity=4)
    outside = np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))
    fill = _drop_specks(~ink & ~np.isin(cc, outside) & (_de(lab, bg) > 15)).astype(bool)
    return [fill] if fill.sum() >= 0.05 * ink.sum() else []


def _blend(c: np.ndarray, fill: np.ndarray, bg: np.ndarray) -> bool:
    """c lies between the fill and background colours: an anti-aliased edge or a glow, not an outline."""
    axis = bg - fill
    t = float((c - fill) @ axis / max(float(axis @ axis), 1e-6))
    return 0 < t < 1 and np.linalg.norm(c - (fill + t * axis)) < 0.25 * np.linalg.norm(axis)


def _outline(rgb, lab, bg, fill: np.ndarray, max_w: int) -> tuple[int, np.ndarray | None, np.ndarray]:
    """(width, RGB colour) of a solid band of one colour all around the fill, (0, None) if none; plus the
    distance of every pixel from the fill."""
    dist = cv2.distanceTransform((~fill).astype(np.uint8), cv2.DIST_L2, 5)
    rings = [(dist > d - 1) & (dist <= d) for d in range(1, max_w + 2)]
    if rings[1].sum() < 20:
        return 0, None, dist
    b = np.median(bg[rings[1]], axis=0)
    # 1-3 px out is past the fill's anti-aliased edge; the ring furthest from the background gives the colour
    c = max((np.median(lab[r], axis=0) for r in rings[1:3] if r.any()), key=lambda v: float(np.linalg.norm(v - b)))
    f = np.median(lab[_core(fill)], axis=0)
    sep = float(np.linalg.norm(c - b))
    if sep < 6 or np.linalg.norm(c - f) < 12 or _blend(c, f, b):
        return 0, None, dist
    dc = _de(lab, c)
    near = (dc < _de(lab, bg)) & (dc < max(12.0, sep))  # nearer the outline colour than the background behind it
    frac = [float(near[r].mean()) if r.any() else 0.0 for r in rings]
    if frac[1] < 0.6 or _lopsided(dist, rings[1], near):  # a band on one side only is a shadow, not an outline
        return 0, None, dist
    width = 2
    while width < max_w and frac[width] >= 0.5:
        width += 1
    band = (dist > 0) & (dist <= width) & near
    around = cv2.dilate(band.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    outer = int((around & ~band & ~fill & ~near).sum())
    if outer < 0.2 * (outer + int((around & fill).sum())):  # enclosed by the "fill": the colours are the other way round
        return 0, None, dist
    return width, np.median(rgb[(dist > 1) & band], axis=0), dist


def _lopsided(dist: np.ndarray, ring: np.ndarray, near: np.ndarray) -> bool:
    """Some side of the fill lacks the band (8 directions away from the strokes): a shadow, even a blurred one."""
    gx, gy = cv2.Sobel(dist, cv2.CV_32F, 1, 0), cv2.Sobel(dist, cv2.CV_32F, 0, 1)
    ring = ring & (np.hypot(gx, gy) > 4)  # skips the ridge midway between two strokes, where no side is defined
    sector = ((np.arctan2(gy, gx) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    fracs = [float(near[ring & (sector == s)].mean()) for s in range(8) if (ring & (sector == s)).sum() >= 10]
    return bool(fracs) and min(fracs) < 0.5


def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = mask[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def _overlap(front: np.ndarray, others: list[np.ndarray], reach: int) -> list[np.ndarray]:
    """For every shift (dy, dx) within +-reach, how many pixels of each mask in others the moved front covers.

    Index [reach + dy, reach + dx]. One FFT cross-correlation per mask instead of a loop over shifts.
    """
    h, w = front.shape
    shape = (h + reach, w + reach)  # zero padding of at least reach keeps these shifts from wrapping around
    f = np.conj(np.fft.rfft2(front.astype(np.float32), shape))
    idx = np.ix_(np.arange(-reach, reach + 1) % shape[0], np.arange(-reach, reach + 1) % shape[1])
    return [np.round(np.fft.irfft2(f * np.fft.rfft2(m.astype(np.float32), shape), shape)[idx]) for m in others]


def _shadow(rgb, lab, bg, front: np.ndarray, reach: int) -> tuple[dict, np.ndarray] | None:
    """A copy of the front layer moved by (dx, dy) behind it: (style, its visible pixels), or None."""
    dist = cv2.distanceTransform((~front).astype(np.uint8), cv2.DIST_L2, 5)
    band = (dist > 1.5) & (dist <= 1.5 * reach + 2)  # past the front's anti-aliased edge
    cand = band & (_de(lab, bg) > 15)
    score, dx, dy, c = 0.0, 0, 0, None
    for _ in range(2):  # the second pass keeps only pixels of the shadow colour the first one found
        if cand.sum() < max(20, 0.03 * front.sum()):
            return None
        hit, inside = _overlap(front, [cand, band], reach)
        iou = hit / np.maximum(inside + cand.sum() - hit, 1)
        iou[reach, reach] = 0
        i, j = np.unravel_index(int(np.argmax(iou)), iou.shape)
        score, dy, dx = float(iou[i, j]), int(i) - reach, int(j) - reach
        seen = _shift(front, dx, dy) & cand
        if seen.sum() < 20:
            return None
        c = np.median(lab[seen], axis=0)
        sep = float(np.median(_de(bg[seen], c)))
        cand &= _de(lab, c) < float(np.clip(0.4 * sep, 6, 15))
    if score < SHADOW_IOU or iou[2 * reach - i, 2 * reach - j] > 0.5 * score:  # a halo fits both ways
        return None
    moved = _shift(front, dx, dy)
    color = np.median(rgb[moved & cand], axis=0)
    blur, footprint = _softness(lab, bg, c, moved, band)
    return {"dx": dx, "dy": dy, "color": to_hex(color), "blur": blur}, footprint


def _softness(lab, bg, c: np.ndarray, moved: np.ndarray, band: np.ndarray) -> tuple[int, np.ndarray]:
    """Gaussian sigma that best matches how the shadow fades into the background, and the area it darkens."""
    span = c - bg
    t = np.einsum("ijk,ijk->ij", lab - bg, span) / np.maximum(np.einsum("ijk,ijk->ij", span, span), 1e-6)
    off_line = np.linalg.norm(lab - bg - t[..., None] * span, axis=-1)  # not a mix of shadow and background
    m = moved.astype(np.float32)
    reach = 2 * max(SHADOW_BLURS) + 1
    near = band & (cv2.dilate(m, np.ones((reach, reach), np.uint8)) > 0) & (off_line < 8)
    obs = np.clip(t[near], 0, 1)
    fits = {s: cv2.GaussianBlur(m, (0, 0), s) if s else m for s in SHADOW_BLURS}
    blur = min(SHADOW_BLURS, key=lambda s: float(np.abs(obs - fits[s][near]).mean()))
    return blur, fits[blur] > 0.05


def _effects(rgb: np.ndarray, ink: np.ndarray, reach: int) -> tuple[np.ndarray, dict, dict, np.ndarray]:
    """(fill mask, outline, shadow, mask of everything the text covers) for the ink found by text_mask."""
    lab = _lab(rgb)
    bg = _background(lab, ink, reach)
    best = None
    for fill in [ink, *_split(lab, ink), *_enclosed(lab, bg, ink)]:
        width, ocolor, dist = _outline(rgb, lab, bg, fill, reach)
        front = dist <= width if width else fill
        found = _shadow(rgb, lab, bg, front, reach)
        covered = front | (cv2.dilate(found[1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) if found else front
        rest = ink & ~fill
        explained = float((rest & covered).sum() / rest.sum()) if rest.any() else 0.0
        if fill is not ink and explained < EXPLAINED:
            continue
        outline = {"width": width, "color": to_hex(ocolor)} if width else NO_OUTLINE
        shadow, extent = (found[0], covered) if found else (NO_SHADOW, covered)
        if best is None or explained > best[0]:
            best = (explained, fill, outline, shadow, extent)
    return best[1:]


# ---- gradient fill ---------------------------------------------------------------------------------------------

def _hat(t: np.ndarray, k: int) -> np.ndarray:
    """(n, k) weights that interpolate k evenly spaced stops linearly at positions t in [0, 1]."""
    pos = t * (k - 1)
    i = np.minimum(pos.astype(int), k - 2)
    f = (pos - i).astype(np.float32)
    w = np.zeros((len(t), k), np.float32)
    w[np.arange(len(t)), i] = 1 - f
    w[np.arange(len(t)), i + 1] = f
    return w


def _gradient(crop: np.ndarray, mask: np.ndarray, color: np.ndarray) -> tuple[bool, dict]:
    """(is the fill a gradient, gradient): GRADIENT_STOPS stops along the angle that explains the stroke colours best.

    A one-colour fill gets its colour at every stop, so switching it to a gradient in the UI starts from there.
    """
    flat = {"angle": 0, "stops": [to_hex(color)] * GRADIENT_STOPS}
    core = _core(mask)
    px = crop[core].astype(np.float32)
    tot = float(((px - px.mean(0)) ** 2).sum()) if len(px) else 0.0
    if len(px) < 20 * GRADIENT_STOPS or tot == 0:
        return False, flat
    ys, xs = np.nonzero(core)
    mys, mxs = np.nonzero(mask)
    # a weak pull towards the median colour keeps a stop with few pixels near it from swinging
    lam = np.sqrt(0.01 * len(px) / GRADIENT_STOPS)
    prior = np.repeat(color[None].astype(np.float32), GRADIENT_STOPS, 0) * lam
    fits = {}
    for angle in range(0, 180, 15):
        w = _hat(ramp(xs, ys, mxs, mys, angle), GRADIENT_STOPS)
        a, y = np.vstack([w, lam * np.eye(GRADIENT_STOPS, dtype=np.float32)]), np.vstack([px, prior])
        stops = np.clip(np.linalg.lstsq(a, y, rcond=None)[0], 0, 255)
        fits[angle] = (1 - float(((px - w @ stops) ** 2).sum()) / tot, stops)
    best = max(r for r, _ in fits.values())
    angle = next(a for a in (0, 90, *fits) if fits[a][0] >= best - 0.02)  # level or upright unless clearly worse
    r2, stops = fits[angle]
    lab = _lab(stops[None])[0]
    if r2 < GRADIENT_R2 or float(np.linalg.norm(lab[:, None] - lab[None], axis=-1).max()) < GRADIENT_DE:
        return False, flat
    return True, {"angle": angle, "stops": [to_hex(c) for c in stops]}


def measure(rgb: np.ndarray, box: Box) -> dict | None:
    """Text colour, fill, ink box, stroke width, outline, shadow, glow and glyph mask inside box; None if no ink.

    'ink' is the fill's box (what new text is anchored to); 'extent' also covers the outline and shadow.
    'fill' is "gradient" when the strokes shade along 'gradient' (angle 0 = left to right, 90 = top to bottom),
    else "solid" in 'color'.
    """
    h, w = rgb.shape[:2]
    bx = pad_box(box, 4, w, h)
    crop = rgb[bx[1]:bx[3], bx[0]:bx[2]]
    if min(crop.shape[:2]) < 4:
        return None
    mask = text_mask(crop)
    if mask.sum() < 10:
        return None
    ys = np.nonzero(mask)[0]
    reach = max(3, round(0.12 * (ys.max() - ys.min() + 1)))  # widest outline and furthest shadow searched
    rb = pad_box(bx, 2 * reach + 4, w, h)
    ox, oy = bx[0] - rb[0], bx[1] - rb[1]
    ink = np.zeros((rb[3] - rb[1], rb[2] - rb[0]), bool)
    ink[oy:oy + mask.shape[0], ox:ox + mask.shape[1]] = mask > 0
    fill, outline, shadow, extent = _effects(rgb[rb[1]:rb[3], rb[0]:rb[2]], ink, reach)
    mask = fill[oy:oy + mask.shape[0], ox:ox + mask.shape[1]].astype(np.uint8)  # the fill lies inside the ink

    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    color = np.median(crop[_core(mask)].astype(np.float32), axis=0)
    shaded, gradient = _gradient(crop, mask, color)
    ys, xs = np.nonzero(mask)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    if outline["width"] or shadow["dx"] or shadow["dy"]:
        radius, strength = 0, 0.0  # the glow probe would read the outline or shadow as a halo
    else:
        radius, strength = _glow(rgb, mask, (bx[0], bx[1]), color)
    eys, exs = np.nonzero(extent)
    return {
        "color": to_hex(color),
        "fill": "gradient" if shaded else "solid",
        "gradient": gradient,
        "ink": [bx[0] + x1, bx[1] + y1, bx[0] + x2, bx[1] + y2],
        "extent": [rb[0] + int(exs.min()), rb[1] + int(eys.min()), rb[0] + int(exs.max()) + 1, rb[1] + int(eys.max()) + 1],
        "stroke": round(float(2 * np.percentile(dt[dt > 0], 90)), 2),
        "outline": outline,
        "shadow": shadow,
        "glow": {"radius": radius, "strength": strength},
        "mask": mask[y1:y2, x1:x2],
    }
