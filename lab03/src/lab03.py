import csv
import glob
import os
import sys
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ======================================================================
# 0. НАЛАШТУВАННЯ
# ======================================================================
WORK_SIDE = 1000
N_IMAGES = 5
IMAGE_NAMES = None      # None = взяти N_IMAGES найрізкіших кадрів; або список імен, напр. ["angle01.jpg", "scale02.jpg"]

SIGMA = 1.5
K_HARRIS = 0.04
THRESH_FRAC = 0.01
NMS_R = 10
N_POINTS = 1000
EPS = 3.0
BLOCK_LIB = 3
MARGIN = 8
EXTRA = True

np.random.seed(42)
rng = np.random.default_rng(42)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


class Tee:
    """Дублює print() і в консоль, і у файл results/output.txt."""
    def __init__(self, *files):
        self.files = files

    def write(self, s):
        for f in self.files:
            f.write(s)

    def flush(self):
        for f in self.files:
            f.flush()


sys.stdout = Tee(sys.__stdout__, open(os.path.join(RES, "output.txt"), "w", encoding="utf-8"))


def save_csv(name, header, rows):
    with open(os.path.join(RES, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        w.writerows(rows)


def save_fig(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# 1. ЗАВАНТАЖЕННЯ ЗОБРАЖЕНЬ
# ======================================================================
def find_images():
    for d in (os.path.join(ROOT, "data", "images"), os.path.join(REPO, "lab01", "data", "dataset")):
        files = []
        for pat in ("*.jpg", "*.JPG", "*.jpeg", "*.png"):
            files += glob.glob(os.path.join(d, pat))
        files = sorted(set(files))
        if files:
            return d, files
    raise SystemExit("Не знайдено зображень: покладіть кадри в lab01/data/dataset (набір із ЛР1) або в lab03/data/images")


def load_gray(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = WORK_SIDE / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


img_dir, all_files = find_images()
print(f"Кадри беруться з: {img_dir} (знайдено {len(all_files)})")
cands = {os.path.basename(f): load_gray(f) for f in all_files}

sharp = {n: float(cv2.Laplacian(g, cv2.CV_64F).var()) for n, g in cands.items()}
if IMAGE_NAMES is None:
    chosen = sorted(sharp, key=sharp.get, reverse=True)[:N_IMAGES]
else:
    chosen = list(IMAGE_NAMES)
chosen.sort()
images = {n: cands[n] for n in chosen}
print("Різкість кадрів (дисперсія лапласіана на зменшеній копії; * = вибрано для експерименту):")
for n in sorted(sharp, key=sharp.get, reverse=True):
    print(f"  {n:20s} {sharp[n]:8.1f} {'*' if n in images else ''}")
save_csv("images_used.csv", ["файл", "різкість", "обрано"], [[n, round(sharp[n], 1), int(n in images)] for n in sorted(sharp)])
first_name = chosen[0]
first = images[first_name]
H0, W0 = first.shape


# ======================================================================
# 2. ДЕТЕКТОРИ
# ======================================================================
def harris_response(gray):
    """КРОКИ 1-5. Відгук Гарріса R для кожного пікселя."""
    g = gray.astype(np.float32)
    Ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    A = cv2.GaussianBlur(Ix * Ix, (0, 0), SIGMA)
    B = cv2.GaussianBlur(Iy * Iy, (0, 0), SIGMA)
    C = cv2.GaussianBlur(Ix * Iy, (0, 0), SIGMA)
    return (A * B - C * C) - K_HARRIS * (A + B) ** 2


def select_top(xy, score, r=NMS_R, n=N_POINTS):
    """КРОК 7. Немаксимальне придушення: беремо точки за спаданням score; точка додається, якщо вона
    далі ніж r px від УСІХ уже доданих. Зупиняємось, коли назбирали n точок.
    Цю саму функцію застосовуємо до Гарріса, SIFT і ORB - так умови для трьох детекторів однакові."""
    order = np.argsort(-score)
    xy = xy[order]
    kept = np.empty((min(n, len(xy)), 2), np.float32)
    m = 0
    for p in xy:
        if m and np.min(np.sum((kept[:m] - p) ** 2, axis=1)) <= r * r:
            continue
        kept[m] = p
        m += 1
        if m == len(kept):
            break
    return kept[:m]


def harris_points(gray, R=None):
    """КРОКИ 6-7. З відгуку R робимо список точок: поріг, локальні максимуми, придушення, топ-N."""
    if R is None:
        R = harris_response(gray)
    cand = (R > THRESH_FRAC * R.max()) & (R == cv2.dilate(R, np.ones((3, 3), np.uint8)))
    ys, xs = np.nonzero(cand)
    return select_top(np.stack([xs, ys], 1).astype(np.float32), R[ys, xs])


sift = cv2.SIFT_create()
orb = cv2.ORB_create(nfeatures=3000)


def cv_points(detector, gray):
    """SIFT/ORB: виявляємо ключові точки, далі те саме придушення й обмеження, що й у Гарріса (за response)."""
    kps = detector.detect(gray, None)
    xy = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
    sc = np.array([k.response for k in kps], np.float32)
    return select_top(xy, sc)


DETECTORS = {"Harris (власний)": harris_points,
             "SIFT": lambda g: cv_points(sift, g),
             "ORB": lambda g: cv_points(orb, g)}


def frac_with_neighbor(P, Q, eps):
    """Частка точок із P, для яких у Q знайдеться точка ближче ніж eps px."""
    if len(P) == 0 or len(Q) == 0:
        return 0.0
    d = np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(2))
    return float((d.min(1) < eps).mean())


# ======================================================================
# 3. ЧАСТИНА A. ВЛАСНИЙ ГАРРІС ПРОТИ cv2.cornerHarris  (кроки 1-8)
# ======================================================================
print("\n=== A. Власний Гарріс проти cv2.cornerHarris ===")
rows = []
for name, g in images.items():
    P_own = harris_points(g)
    R_lib = cv2.cornerHarris(g.astype(np.float32), BLOCK_LIB, 3, K_HARRIS)
    P_lib = harris_points(g, R_lib)
    f = frac_with_neighbor(P_own, P_lib, 2.0)
    rows.append([name, len(P_own), len(P_lib), round(f * 100, 1)])
    print(f"  {name:20s} власних {len(P_own):4d}, бібліотечних {len(P_lib):4d}, збіг {f * 100:5.1f} % (орієнтир > 90 %)")
print(f"  середній збіг: {np.mean([r[3] for r in rows]):.1f} %  (якщо < 50 % - найімовірніше переплутано порядок кроків 3 і 4)")
print("  Чому не 100 %: у cv2.cornerHarris суму по вікну рахує рівномірний (box) фільтр, у нашому коді - гауссіан σ=1.5;"
      " на зернистих текстурах багато точок майже однакової сили, і невелика різниця вікна змінює, яку з них обрано.")
save_csv("a_harris_check.csv", ["кадр", "точок власний", "точок бібліотечний", "збіг, %"], rows)

P_own, P_lib = harris_points(first), harris_points(first, cv2.cornerHarris(first.astype(np.float32), BLOCK_LIB, 3, K_HARRIS))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for a, P, t in zip(ax, (P_own, P_lib), (f"власний Гарріс ({len(P_own)} точок)", f"cv2.cornerHarris ({len(P_lib)} точок)")):
    a.imshow(first, cmap="gray")
    a.plot(P[:, 0], P[:, 1], "r.", ms=3)
    a.set_title(t)
    a.set_xlabel("x, піксель")
    a.set_ylabel("y, піксель")
save_fig(fig, "a_harris_compare.png")

# ======================================================================
# 4. ЧАСТИНА B. ЧУТЛИВІСТЬ ГАРРІСА ДО МАСШТАБУ  (кроки 9-10)
# ======================================================================
print("\n=== B. Чутливість до масштабу: зменшення вдвічі ===")
rows = []
for name, g in images.items():
    small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    out = []
    for dname in ("Harris (власний)", "SIFT"):
        P1 = DETECTORS[dname](g)
        P2 = DETECTORS[dname](small) * 2 + 0.5
        out.append(frac_with_neighbor(P1, P2, EPS))
    rows.append([name, round(out[0] * 100, 1), round(out[1] * 100, 1)])
    print(f"  {name:20s} Гарріс: {out[0] * 100:5.1f} % точок оригіналу знайдено й на зменшеному кадрі | SIFT (для порівняння): {out[1] * 100:5.1f} %")
print(f"  середнє: Гарріс {np.mean([r[1] for r in rows]):.1f} %, SIFT {np.mean([r[2] for r in rows]):.1f} %")
save_csv("b_scale_sensitivity.csv", ["кадр", "Гарріс, % збігу", "SIFT, % збігу"], rows)

# ======================================================================
# 5. ЧАСТИНА C. SIFT І ORB  (кроки 11-13)
# ======================================================================
print("\n=== C. SIFT і ORB: точки, дескриптори, час (кадр", first_name + ") ===")
sift_d = cv2.SIFT_create()
orb_d = cv2.ORB_create(nfeatures=1000)
rows = []
for name, det in (("SIFT", sift_d), ("ORB", orb_d)):
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        kps, des = det.detectAndCompute(first, None)
        times.append((time.perf_counter() - t0) * 1000)
    rows.append([name, len(kps), des.shape[1], str(des.dtype), round(float(np.median(times)), 1)])
    print(f"  {name:5s}: точок {len(kps):5d}, довжина дескриптора {des.shape[1]:3d}, тип {des.dtype}, час {np.median(times):7.1f} мс")
t0 = time.perf_counter()
harris_points(first)
rows.append(["Harris (власний)", len(harris_points(first)), "-", "-", round((time.perf_counter() - t0) * 1000, 1)])
print(f"  Harris (власний): точок {rows[-1][1]}, дескриптора немає (лише координати), час {rows[-1][4]} мс")
save_csv("c_detectors_info.csv", ["детектор", "точок", "розмірність дескриптора", "тип даних", "час, мс"], rows)

fig, ax = plt.subplots(1, 2, figsize=(15, 6))
color = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
for a, (name, det) in zip(ax, (("SIFT", sift_d), ("ORB", orb_d))):
    kps = sorted(det.detect(first, None), key=lambda k: -k.response)[:200]
    vis = cv2.drawKeypoints(color, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    a.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    a.set_title(f"{name}: 200 найкращих точок (радіус = масштаб, лінія = орієнтація)")
    a.set_xlabel("x, піксель")
    a.set_ylabel("y, піксель")
save_fig(fig, "c_keypoints.png")

# ======================================================================
# 6. ЧАСТИНА D. ЕКСПЕРИМЕНТ НА ПОВТОРЮВАНІСТЬ  (кроки 14-17)
# ======================================================================
I3 = np.eye(3)

def t_rotation(g, th):
    h, w = g.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), th, 1.0)
    H = np.vstack([M, [0, 0, 1]])
    return cv2.warpPerspective(g, H, (w, h)), H


def t_scale(g, s):
    h, w = g.shape
    H = np.diag([s, s, 1.0])
    return cv2.warpPerspective(g, H, (round(w * s), round(h * s))), H


def t_brightness(g, b):
    return np.clip(g.astype(np.float32) * b, 0, 255).astype(np.uint8), I3


def t_noise(g, sigma):
    out = g.astype(np.float32) + rng.normal(0, sigma, g.shape)
    return np.clip(out, 0, 255).astype(np.uint8), I3


def t_blur(g, sigma):
    return (cv2.GaussianBlur(g, (0, 0), sigma) if sigma > 0 else g.copy()), I3


def t_contrast(g, c):
    m = g.mean()
    return np.clip((g.astype(np.float32) - m) * c + m, 0, 255).astype(np.uint8), I3


# крок 16: сітка експериментів
EXPERIMENTS = {
    "rotation": ("кут повороту, градуси", np.arange(0, 91, 10), t_rotation),
    "scale": ("масштаб s", np.arange(0.5, 2.01, 0.25), t_scale),
    "brightness": ("множник яскравості", np.round(np.arange(0.5, 1.51, 0.1), 1), t_brightness),
    "noise": ("σ гауссового шуму, рівні яскравості", np.arange(0, 21, 5), t_noise),
}
if EXTRA:
    EXPERIMENTS["blur"] = ("σ гауссового розмиття, px (додатково)", np.arange(0, 5, 1), t_blur)
    EXPERIMENTS["contrast"] = ("множник контрасту (додатково)", np.round(np.arange(0.5, 1.51, 0.25), 2), t_contrast)


def repeatability(P1, P2, H, valid):
    """КРОК 15. Повторюваність: яка частка точок знайдена на обох кадрах.
    1) P1 переносимо через H; 2) лишаємо лише точки, що потрапили в «живу» область перетвореного кадру
    (після повороту з'являються чорні кути - точки біля них хибні, тому їх не рахуємо);
    3) рахуємо пари на відстані < EPS; 4) ділимо на min(|P1|, |P2|)."""
    if len(P1) == 0 or len(P2) == 0:
        return np.nan
    mapped = cv2.perspectiveTransform(P1.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    hh, ww = valid.shape

    def inside(P):
        x, y = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int)
        ok = (x >= 0) & (x < ww) & (y >= 0) & (y < hh)
        ok[ok] = valid[y[ok], x[ok]] > 0
        return ok

    A, B = mapped[inside(mapped)], P2[inside(P2)]
    if len(A) == 0 or len(B) == 0:
        return np.nan
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(2))
    n_corr = min((d.min(1) < EPS).sum(), (d.min(0) < EPS).sum())
    return float(n_corr / min(len(A), len(B)))


print("\n=== D. Повторюваність (середнє по", len(images), "кадрах) ===")
base = {(n, d): DETECTORS[d](g) for n, g in images.items() for d in DETECTORS}
print("  кількість точок на оригіналах (середнє): " +
      ", ".join(f"{d}: {np.mean([len(base[(n, d)]) for n in images]):.0f}" for d in DETECTORS))
print("  (порівнювати детектори коректно лише за однакового ліміту точок; якщо Гарріс дає суттєво менше за N_POINTS -"
      " зменште THRESH_FRAC, напр. до 0.001)")
long_rows = []
t_start = time.time()
for ename, (xlabel, params, fn) in EXPERIMENTS.items():
    res = {d: np.full((len(params), len(images)), np.nan) for d in DETECTORS}
    for j, (n, g) in enumerate(images.items()):
        for i, p in enumerate(params):
            g2, H = fn(g, p)
            valid = cv2.warpPerspective(np.full(g.shape, 255, np.uint8), H, (g2.shape[1], g2.shape[0]))
            valid = cv2.erode(valid, np.ones((2 * MARGIN + 1, 2 * MARGIN + 1), np.uint8))
            for d, det in DETECTORS.items():
                res[d][i, j] = repeatability(base[(n, d)], det(g2), H, valid)
    fig = plt.figure(figsize=(7, 4.5))
    for d in DETECTORS:
        m, s = np.nanmean(res[d], axis=1), np.nanstd(res[d], axis=1)
        plt.errorbar(params, m, s, marker="o", capsize=3, label=d)
        for p, mi, si in zip(params, m, s):
            long_rows.append([ename, float(p), d, round(float(mi), 3), round(float(si), 3), len(images)])
    plt.xlabel(xlabel)
    plt.ylabel("повторюваність (частка повторно знайдених точок)")
    plt.ylim(0, 1.05)
    plt.grid(alpha=.3)
    plt.legend()
    plt.title(f"Повторюваність: {ename} (середнє ± std по {len(images)} кадрах)", fontsize=10)
    save_fig(fig, f"d_repeat_{ename}.png")
    print(f"  {ename:10s} готово ({time.time() - t_start:.0f} с)")
save_csv("d_repeatability.csv", ["перетворення", "параметр", "детектор", "повторюваність, сер.", "std", "кадрів"], long_rows)


def get(e, p, d):
    return next(r[3] for r in long_rows if r[0] == e and abs(r[1] - p) < 1e-9 and r[2] == d)


print("\n=== Ключові числа ===")
print("контроль: без перетворення (поворот 0°) - повторюваність має бути ≈ 1.0:",
      {d: get("rotation", 0, d) for d in DETECTORS})
print("поворот 30° (орієнтир: SIFT > 0.6):", {d: get("rotation", 30, d) for d in DETECTORS})
print("масштаб 0.5 (орієнтир: Гарріс помітно нижче за SIFT):", {d: get("scale", 0.5, d) for d in DETECTORS})
print("масштаб 2.0:", {d: get("scale", 2.0, d) for d in DETECTORS})
print("шум σ=20:", {d: get("noise", 20, d) for d in DETECTORS})