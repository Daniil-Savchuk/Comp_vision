import csv
import glob
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ======================================================================
# 0. НАЛАШТУВАННЯ
# ======================================================================
WORK_SIDE = 1400
SERIES = None
SERIES_STEP = 2
SERIES_LEN = 5
PAIR_INDEX = 0

T_LIST = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
T_RAW = 0.9
T_WORK = 0.8
TAU_LIST = (1, 2, 3, 5, 8, 12, 20)
TAU_WORK = 3.0
N_ITER = 2000
P_CONF = 0.99
MIN_INLIERS = 12
MIN_RATIO = 0.40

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


def show(ax, bgr, title):
    """Показує BGR-картинку в осях matplotlib з підписами осей."""
    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x, піксель")
    ax.set_ylabel("y, піксель")


# ======================================================================
# 1. ЗАВАНТАЖЕННЯ КАДРІВ І СЕРІЇ
# ======================================================================
def list_images(folder):
    files = []
    for pat in ("*.jpg", "*.JPG", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(folder, pat))
    return sorted(set(files))


def find_images():
    for d in (os.path.join(ROOT, "data", "images"), os.path.join(REPO, "lab01", "data", "dataset")):
        files = list_images(d)
        if files:
            return d, files
    raise SystemExit("Не знайдено зображень: покладіть кадри в lab01/data/dataset (набір із ЛР1) або в lab04/data/images")


def load(path):
    """Читає кольоровий кадр і зменшує до WORK_SIDE px по довшій стороні (INTER_AREA)."""
    img = cv2.imread(path)
    s = WORK_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


img_dir, all_files = find_images()
by_name = {os.path.basename(f): f for f in all_files}
angle_files = [n for n in sorted(by_name) if n.lower().startswith("angle")] or sorted(by_name)
if SERIES is None:
    series_names = angle_files[::SERIES_STEP][:SERIES_LEN]
else:
    series_names = list(SERIES)
assert len(series_names) >= 3, "У серії має бути щонайменше 3 кадри"
print(f"Кадри беруться з: {img_dir}")
print("Серія для панорами (по порядку зліва направо):", series_names)
frames = [load(by_name[n]) for n in series_names]
shapes = {f.shape for f in frames}
assert len(shapes) == 1, f"Кадри серії мають різний розмір {shapes}: усі мають бути в одній орієнтації (всі вертикальні або всі горизонтальні)"
H_IMG, W_IMG = frames[0].shape[:2]

# ======================================================================
# 2. ОЗНАКИ, ЗІСТАВЛЕННЯ, ДОПОМІЖНІ ФУНКЦІЇ
# ======================================================================
sift = cv2.SIFT_create()
bf = cv2.BFMatcher(cv2.NORM_L2)


def features(img):
    """Ключові точки й дескриптори SIFT (на сірому зображенні)."""
    return sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)


def knn_both(fa, fb):
    """Для кожного дескриптора A знаходить 2 найближчих у B (для критерію Лоу) і найближчого навпаки (для взаємної перевірки)."""
    forward = [p for p in bf.knnMatch(fa[1], fb[1], k=2) if len(p) == 2]
    backward = {m.queryIdx: m.trainIdx for m in bf.match(fb[1], fa[1])}
    return forward, backward


def select(forward, backward, T, mutual):
    """Критерій відношення відстаней Лоу: пара лишається, якщо d1 < T*d2 (найближчий сусід помітно ближчий за другого).
    Взаємна перевірка: A обрала B, і B теж обрала A як найкращу."""
    out = [m for m, n in forward if m.distance < T * n.distance]
    if mutual:
        out = [m for m in out if backward.get(m.trainIdx) == m.queryIdx]
    return out


def to_points(fa, fb, matches):
    src = np.float32([fa[0][m.queryIdx].pt for m in matches]).reshape(-1, 2)
    dst = np.float32([fb[0][m.trainIdx].pt for m in matches]).reshape(-1, 2)
    return src, dst


def reproj_err(H, src, dst):
    """Похибка репроєкції кожної пари: відстань (px) між H·src і dst."""
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    return np.linalg.norm(proj - dst, axis=1)


def ransac_homography(src, dst, tau, n_iter=N_ITER):
    """КРОК 8. Власний RANSAC.
    Повторюємо n_iter разів: беремо 4 випадкові пари -> гомографія за цими 4 парами -> скільки пар узгоджені (похибка < tau).
    Запам'ятовуємо вибірку з найбільшою кількістю узгоджених. Наприкінці перераховуємо H за ВСІМА узгодженими парами."""
    n = len(src)
    best_mask, best_count = None, -1
    for _ in range(n_iter):
        idx = rng.choice(n, 4, replace=False)
        try:
            H = cv2.getPerspectiveTransform(src[idx], dst[idx])
        except cv2.error:
            continue
        mask = reproj_err(H, src, dst) < tau
        if mask.sum() > best_count:
            best_mask, best_count = mask, int(mask.sum())
    if best_mask is None or best_count < 4:
        return None, np.zeros(n, bool)
    H, _ = cv2.findHomography(src[best_mask], dst[best_mask], 0)
    return H, best_mask


def needed_iterations(inlier_frac, s=4, p=P_CONF):
    """КРОК 9. Скільки ітерацій потрібно, щоб з імовірністю p хоч раз узяти вибірку без викидів: N = log(1-p) / log(1-(1-eps)^s),
    де eps - частка викидів, s = 4 - розмір вибірки."""
    w = inlier_frac ** s
    if w <= 0:
        return float("inf")
    if w >= 1:
        return 1.0
    return float(np.log(1 - p) / np.log(1 - w))


def overlap_percent(H, shape_a, shape_b):
    """Яку частку кадру B займає кадр A після перенесення гомографією H (оцінка перекриття, %)."""
    ha, wa = shape_a[:2]
    hb, wb = shape_b[:2]
    poly = cv2.perspectiveTransform(np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]).reshape(-1, 1, 2), H).reshape(-1, 2).astype(np.float32)
    if not cv2.isContourConvex(poly):
        return float("nan")
    area, _ = cv2.intersectConvexConvex(poly, np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]]))
    return 100.0 * area / (wb * hb) if wb * hb else float("nan")


def analyse_pair(fa, fb, shape_a, shape_b, T=T_WORK, tau=TAU_WORK):
    """Повний конвеєр для пари кадрів: зіставлення (Лоу + взаємна) -> власний RANSAC -> метрики."""
    forward, backward = knn_both(fa, fb)
    cand = select(forward, backward, T, mutual=True)
    res = dict(n_cand=len(cand), H=None, inliers=0, ratio=0.0, err=float("nan"), overlap=float("nan"), cand=cand,
               mask=np.zeros(len(cand), bool))
    if len(cand) < 4:
        return res
    src, dst = to_points(fa, fb, cand)
    H, mask = ransac_homography(src, dst, tau)
    if H is None:
        return res
    res.update(H=H, mask=mask, inliers=int(mask.sum()), ratio=float(mask.mean()),
               err=float(reproj_err(H, src[mask], dst[mask]).mean()), overlap=overlap_percent(H, shape_a, shape_b))
    return res


print("\nОбчислюю ознаки SIFT для кадрів серії...")
feats = [features(f) for f in frames]
print("  ключових точок на кадрах:", [len(f[0]) for f in feats])

# ======================================================================
# 3. ЧАСТИНА A. ЗІСТАВЛЕННЯ  (кроки 1-5)
# ======================================================================
print("\n=== A. Зіставлення дескрипторів (кадри", series_names[PAIR_INDEX], "->", series_names[PAIR_INDEX + 1], ") ===")
fa, fb = feats[PAIR_INDEX], feats[PAIR_INDEX + 1]
img_a, img_b = frames[PAIR_INDEX], frames[PAIR_INDEX + 1]
forward, backward = knn_both(fa, fb)
rows = []
print("  T      кандидатів (Лоу)   кандидатів (Лоу + взаємна перевірка)")
for T in T_LIST:
    n1, n2 = len(select(forward, backward, T, False)), len(select(forward, backward, T, True))
    rows.append([T, n1, n2])
    print(f"  {T:<5}  {n1:8d}            {n2:8d}")
save_csv("a_ratio_test.csv", ["поріг T", "кандидатів (Лоу)", "кандидатів (Лоу + взаємна)"], rows)

cand_raw = select(forward, backward, T_RAW, mutual=False)
src_raw, dst_raw = to_points(fa, fb, cand_raw)
print(f"  «сирих» кандидатів при T = {T_RAW} (без взаємної перевірки): {len(cand_raw)}")

show_idx = rng.choice(len(cand_raw), min(120, len(cand_raw)), replace=False)
vis = cv2.drawMatches(img_a, fa[0], img_b, fb[0], [cand_raw[i] for i in show_idx], None,
                      matchColor=(0, 200, 255), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
fig = plt.figure(figsize=(14, 7))
show(plt.gca(), vis, f"Сирі кандидати (T = {T_RAW}): помилкові відповідності - лінії, що перетинають решту")
save_fig(fig, "a_matches_raw.png")

# ======================================================================
# 4. ЧАСТИНА B. ЧОМУ ПОТРІБЕН РОБАСТНИЙ МЕТОД  (кроки 6-7)
# ======================================================================
print("\n=== B. Гомографія методом найменших квадратів на даних із викидами ===")
H_ls, _ = cv2.findHomography(src_raw, dst_raw, 0)
err_ls = reproj_err(H_ls, src_raw, dst_raw)
print(f"  похибка репроєкції МНК: середня {err_ls.mean():.1f} px, медіана {np.median(err_ls):.1f} px (орієнтир: десятки-сотні px)")
H_rs, mask_rs = ransac_homography(src_raw, dst_raw, TAU_WORK)
h_b, w_b = img_b.shape[:2]
fig, ax = plt.subplots(1, 2, figsize=(14, 7))
for a, H, t in zip(ax, (H_ls, H_rs), (f"МНК (середня похибка {err_ls.mean():.0f} px)", "власний RANSAC")):
    warped = cv2.warpPerspective(img_a, H, (w_b, h_b))
    show(a, cv2.addWeighted(warped, 0.5, img_b, 0.5, 0), "Накладання: " + t)
save_fig(fig, "b_least_squares.png")

# ======================================================================
# 5. ЧАСТИНА C. ВЛАСНИЙ RANSAC  (кроки 8-12)
# ======================================================================
print("\n=== C. Власний RANSAC ===")
n_raw = len(src_raw)
inl_frac = float(mask_rs.mean())
need = needed_iterations(inl_frac)
print(f"  кандидатів {n_raw}, узгоджених (τ = {TAU_WORK} px) {int(mask_rs.sum())} ({inl_frac * 100:.1f} %), частка викидів ε = {1 - inl_frac:.2f}")
print(f"  потрібно ітерацій за формулою (p = {P_CONF}, s = 4): {need:.0f}; задано: {N_ITER}  ->  "
      f"{'достатньо' if N_ITER >= need else 'ЗАМАЛО, збільште N_ITER'}")

print("\n  τ, px | власний RANSAC: узгоджених, похибка | cv2.RANSAC: узгоджених, похибка")
rows = []
for tau in TAU_LIST:
    H_o, m_o = ransac_homography(src_raw, dst_raw, tau)
    H_c, m_c = cv2.findHomography(src_raw, dst_raw, cv2.RANSAC, float(tau))
    m_c = m_c.ravel().astype(bool)
    e_o = reproj_err(H_o, src_raw[m_o], dst_raw[m_o]).mean() if m_o.any() else float("nan")
    e_c = reproj_err(H_c, src_raw[m_c], dst_raw[m_c]).mean() if m_c.any() else float("nan")
    rows.append([tau, int(m_o.sum()), round(float(e_o), 3), int(m_c.sum()), round(float(e_c), 3)])
    print(f"  {tau:5} | {int(m_o.sum()):14d}, {e_o:8.3f}        | {int(m_c.sum()):14d}, {e_c:8.3f}")
save_csv("c_ransac_threshold.csv", ["τ, px", "узгоджених (власний)", "похибка (власний), px", "узгоджених (cv2)", "похибка (cv2), px"], rows)
R = np.array(rows, float)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(R[:, 0], R[:, 1], "o-", label="власний RANSAC")
ax[0].plot(R[:, 0], R[:, 3], "s--", label="cv2.findHomography(RANSAC)")
ax[0].set_ylabel("кількість узгоджених пар")
ax[1].plot(R[:, 0], R[:, 2], "o-", label="власний RANSAC")
ax[1].plot(R[:, 0], R[:, 4], "s--", label="cv2.findHomography(RANSAC)")
ax[1].set_ylabel("середня похибка репроєкції на узгоджених, px")
for a in ax:
    a.set_xlabel("поріг узгодженості τ, px")
    a.grid(alpha=.3)
    a.legend()
save_fig(fig, "c_ransac_threshold.png")
print("  Орієнтир практикуму: плато при τ = 2-5 px і різке зростання кількості «узгоджених» після 8-10 px (захоплення викидів).")

src_in = [m for m, ok in zip(cand_raw, mask_rs) if ok]
src_out = [m for m, ok in zip(cand_raw, mask_rs) if not ok]
vis = cv2.drawMatches(img_a, fa[0], img_b, fb[0], [src_out[i] for i in rng.choice(len(src_out), min(100, len(src_out)), replace=False)] if src_out else [], None,
                      matchColor=(0, 0, 255), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
vis = cv2.drawMatches(img_a, fa[0], img_b, fb[0], [src_in[i] for i in rng.choice(len(src_in), min(100, len(src_in)), replace=False)] if src_in else [], vis,
                      matchColor=(0, 200, 0), flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG | cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
fig = plt.figure(figsize=(14, 7))
show(plt.gca(), vis, f"RANSAC (τ = {TAU_WORK} px): зелені - узгоджені ({len(src_in)}), червоні - відкинуті ({len(src_out)}); показано до 100 ліній кожного кольору")
save_fig(fig, "c_inliers.png")

# ======================================================================
# 6. ЧАСТИНА D. ПАНОРАМА  (кроки 13-16)
# ======================================================================
print("\n=== D. Панорама з серії", series_names, "===")
pair_H, pair_rows, errs_all = [], [], []
print("  пара                          кандидатів  узгоджених  частка, %  похибка, px  перекриття, %")
for i in range(len(frames) - 1):
    r = analyse_pair(feats[i], feats[i + 1], frames[i].shape, frames[i + 1].shape)
    name = f"{series_names[i]} -> {series_names[i + 1]}"
    print(f"  {name:28s}  {r['n_cand']:8d}  {r['inliers']:9d}  {r['ratio'] * 100:8.1f}  {r['err']:10.3f}  {r['overlap']:12.1f}")
    pair_rows.append([name, r["n_cand"], r["inliers"], round(r["ratio"] * 100, 1), round(r["err"], 3), round(r["overlap"], 1)])
    if r["H"] is None or r["inliers"] < MIN_INLIERS:
        raise SystemExit(f"Пара {name}: замало узгоджених точок ({r['inliers']}). Перекриття надто мале або сцена непридатна - "
                         f"змініть SERIES_STEP (менший крок = більше перекриття) або виберіть кадри в SERIES.")
    if r["ratio"] < MIN_RATIO:
        print(f"    УВАГА: частка узгоджених {r['ratio'] * 100:.0f} % < {MIN_RATIO * 100:.0f} % (орієнтир практикуму)")
    pair_H.append(r["H"])
    errs_all.append(r["err"])
save_csv("d_pairs.csv", ["пара", "кандидатів", "узгоджених", "частка, %", "похибка репроєкції, px", "перекриття, %"], pair_rows)
print(f"  середня похибка репроєкції на узгоджених точках усіх пар: {np.mean(errs_all):.3f} px (об'єктивна міра якості панорами)")

c = len(frames) // 2
H_to_ref = [None] * len(frames)
H_to_ref[c] = np.eye(3)
for i in range(c - 1, -1, -1):
    H_to_ref[i] = H_to_ref[i + 1] @ pair_H[i]
for i in range(c + 1, len(frames)):
    H_to_ref[i] = H_to_ref[i - 1] @ np.linalg.inv(pair_H[i - 1])
H_to_ref = [H / H[2, 2] for H in H_to_ref]
print(f"  опорний кадр: {series_names[c]}")

corners = np.float32([[0, 0], [W_IMG, 0], [W_IMG, H_IMG], [0, H_IMG]]).reshape(-1, 1, 2)
all_pts = np.vstack([cv2.perspectiveTransform(corners, H).reshape(-1, 2) for H in H_to_ref])
x_min, y_min = np.floor(all_pts.min(0)).astype(int)
x_max, y_max = np.ceil(all_pts.max(0)).astype(int)
canvas_w, canvas_h = int(x_max - x_min), int(y_max - y_min)
print(f"  розмір полотна: {canvas_w}x{canvas_h} px")
assert canvas_w * canvas_h < 1.2e8, "Полотно завелике: гомографії розійшлися (перевірте, що кадри зняті поворотом з однієї точки)"
shift = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], float)

acc = np.zeros((canvas_h, canvas_w, 3), np.float32)
wsum = np.zeros((canvas_h, canvas_w), np.float32)
for img, H in zip(frames, H_to_ref):
    M = shift @ H
    warped = cv2.warpPerspective(img, M, (canvas_w, canvas_h))
    valid = cv2.warpPerspective(np.full((H_IMG, W_IMG), 255, np.uint8), M, (canvas_w, canvas_h))
    w = cv2.distanceTransform((valid > 0).astype(np.uint8), cv2.DIST_L2, 3)
    acc += warped.astype(np.float32) * w[..., None]
    wsum += w
pano = (acc / np.maximum(wsum, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
cv2.imwrite(os.path.join(RES, "panorama.jpg"), pano)
fig = plt.figure(figsize=(14, 6))
show(plt.gca(), pano, f"Панорама з {len(frames)} кадрів (опорний - {series_names[c]})")
save_fig(fig, "d_panorama.png")

# ======================================================================
# 7. ЧАСТИНА E. ВИПАДКИ ВІДМОВИ  (крок 17)
# ======================================================================
print("\n=== E. Випадки відмови ===")
fail_cases = []
if len(angle_files) >= 2 and angle_files[0] != angle_files[-1]:
    fail_cases.append(("мале перекриття (найвіддаленіші кадри набору)", by_name[angle_files[0]], by_name[angle_files[-1]]))
for label, key in (("паралакс (камеру зсунули вбік)", "parallax"), ("повторюваний візерунок", "pattern")):
    pair = sorted(set(glob.glob(os.path.join(ROOT, "data", "fail", key + "*"))))
    if len(pair) >= 2:
        fail_cases.append((label, pair[0], pair[1]))
if len(fail_cases) == 1:
    print("  (щоб відтворити паралакс або повторюваний візерунок, покладіть по 2 фото в lab04/data/fail/: parallax1.jpg, parallax2.jpg;"
          " pattern1.jpg, pattern2.jpg - необов'язково)")
rows = []
for label, pa, pb in fail_cases:
    ia, ib = load(pa), load(pb)
    fa_, fb_ = features(ia), features(ib)
    r = analyse_pair(fa_, fb_, ia.shape, ib.shape)
    verdict = "ВІДМОВА" if (r["H"] is None or r["inliers"] < MIN_INLIERS or r["ratio"] < MIN_RATIO) else "працює"
    print(f"  {label}: {os.path.basename(pa)} -> {os.path.basename(pb)}: кандидатів {r['n_cand']}, узгоджених {r['inliers']} "
          f"({r['ratio'] * 100:.1f} %), похибка {r['err']:.2f} px, перекриття {r['overlap']:.1f} % -> {verdict}")
    rows.append([label, os.path.basename(pa), os.path.basename(pb), r["n_cand"], r["inliers"], round(r["ratio"] * 100, 1),
                 round(r["err"], 3), round(r["overlap"], 1), verdict])
    if r["H"] is not None:
        warped = cv2.warpPerspective(ia, r["H"], (ib.shape[1], ib.shape[0]))
        fig, ax = plt.subplots(1, 2, figsize=(14, 6))
        show(ax[0], ib, "кадр B")
        show(ax[1], cv2.addWeighted(warped, 0.5, ib, 0.5, 0), f"накладання A на B: {label}")
        save_fig(fig, f"e_failure_{len(rows)}.png")
save_csv("e_failures.csv", ["випадок", "кадр A", "кадр B", "кандидатів", "узгоджених", "частка, %", "похибка, px", "перекриття, %", "вердикт"], rows)

print("\n=== Ключові числа ===")
print(f"  МНК: середня похибка {err_ls.mean():.1f} px; RANSAC (τ = {TAU_WORK}): {int(mask_rs.sum())} узгоджених із {n_raw}")
print(f"  панорама: {len(frames)} кадрів, полотно {canvas_w}x{canvas_h}, середня похибка {np.mean(errs_all):.3f} px, "
      f"частки узгоджених по парах: {[r[3] for r in pair_rows]} %")