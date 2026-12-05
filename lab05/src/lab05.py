import csv
import glob
import os
import re
import sys
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

# ======================================================================
# 0. НАЛАШТУВАННЯ
# ======================================================================
WORK_SIDE = 1600
BASELINE_MM = 65
CAMERA_PARAMS = None
NUM_DISP_LIST = (64, 128, 192)
BLOCK_LIST = (5, 9, 15, 21)
UNIQ_LIST = (5, 10, 15)
BEST = None
OBJECTS =  [("миша", (100, 800), 0.2), ("край монітору", (620, 400), 0.55), ("фігурка кіт", (220, 700), 0.75), ("монстер вікінги", (1000, 600), 0.5), ("люкс парфум", (1400, 600), 0.45)]
SIZE_CHECKS = [("монстер вікінги", (950, 600), (1050, 600), 66.0), ("фігурка кіт", (220, 700), (270, 700), 20.0), ("люкс парфум", (1350, 700), (1550, 600), 65.0)]
Z_MIN_M, Z_MAX_M = 0.3, 8.0
LOW_TEXTURE_STD = 6.0
CLOUD_STRIDE = 3

np.random.seed(42)
ND_NEED = 0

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


def scale_K(K, s):
    """Матриця камери при зміні розміру зображення в s разів: fx, fy, cx, cy масштабуються (коефіцієнти дисторсії - ні)."""
    K2 = K.astype(np.float64).copy()
    K2[:2] *= s
    return K2


def find_one(folder, stem):
    c = sorted(glob.glob(os.path.join(folder, stem + ".*")))
    return c[0] if c else None


def read_pfm(path):
    """Читає карту диспаратності у форматі PFM (Middlebury). Невідомі пікселі = inf."""
    with open(path, "rb") as f:
        header = f.readline().decode().strip()
        w, h = map(int, f.readline().decode().split())
        scale = float(f.readline().decode().strip())
        data = np.fromfile(f, "<f4" if scale < 0 else ">f4")
    data = data.reshape((h, w, 3) if header == "PF" else (h, w))
    return np.flipud(data).astype(np.float32)


# ======================================================================
# 1. ВХІДНІ ДАНІ
# ======================================================================
PAIR_DIR, MB_DIR = os.path.join(ROOT, "data", "pair"), os.path.join(ROOT, "data", "middlebury")
left_path, right_path = find_one(PAIR_DIR, "left"), find_one(PAIR_DIR, "right")
if left_path and right_path:
    VARIANT = 2
elif os.path.exists(os.path.join(MB_DIR, "im0.png")):
    VARIANT = 3
else:
    raise SystemExit("Немає даних. Варіант 2: покладіть left.JPG і right.JPG у lab05/data/pair/. "
                     "Варіант 3: покладіть im0.png, im1.png, calib.txt, disp0GT.pfm (або disp0.pfm) у lab05/data/middlebury/.")
print(f"Варіант вхідних даних: {VARIANT} ({'власна пара з одного телефона' if VARIANT == 2 else 'набір Middlebury'})")

gt = None
if VARIANT == 3:
    imL, imR = cv2.imread(os.path.join(MB_DIR, "im0.png")), cv2.imread(os.path.join(MB_DIR, "im1.png"))
    txt = open(os.path.join(MB_DIR, "calib.txt")).read()
    num = lambda key: float(re.search(rf"{key}=([-\d.eE+]+)", txt).group(1))
    cam0 = np.array([float(v) for v in re.search(r"cam0=\[([^\]]+)\]", txt).group(1).replace(";", " ").split()]).reshape(3, 3)
    f_px, cx, cy, B_MM, DOFFS = cam0[0, 0], cam0[0, 2], cam0[1, 2], num("baseline"), num("doffs")
    gt_path = next((p for p in (os.path.join(MB_DIR, "disp0GT.pfm"), os.path.join(MB_DIR, "disp0.pfm")) if os.path.exists(p)), None)
    gt = read_pfm(gt_path) if gt_path else None
    s = min(1.0, WORK_SIDE / max(imL.shape[:2]))
    if s < 1:
        imL, imR = (cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for i in (imL, imR))
        if gt is not None:
            gt = cv2.resize(gt, (imL.shape[1], imL.shape[0]), interpolation=cv2.INTER_NEAREST) * s
        f_px, cx, cy, DOFFS = f_px * s, cx * s, cy * s, DOFFS * s
    rectL, rectR = imL, imR
    valid_left = np.full(rectL.shape[:2], 255, np.uint8)
    print(f"  кадр {rectL.shape[1]}x{rectL.shape[0]}, f = {f_px:.1f} px, база = {B_MM:.1f} мм, doffs = {DOFFS:.1f} px, еталон: {'є' if gt is not None else 'немає'}")

else:
    assert BASELINE_MM is not None, "Впишіть BASELINE_MM (зсув камери між кадрами в мм, виміряний лінійкою) на початку файлу"
    B_MM = float(BASELINE_MM)
    imL, imR = cv2.imread(left_path), cv2.imread(right_path)
    assert imL.shape == imR.shape, "left і right мають бути однакового розміру й орієнтації"
    # ---- параметри камери з ЛР2 ----
    params_path = next((p for p in (CAMERA_PARAMS, os.path.join(ROOT, "data", "camera_params.yml"),
                                    os.path.join(REPO, "lab02", "results", "camera_params.yml")) if p and os.path.exists(p)), None)
    assert params_path, "Не знайдено camera_params.yml (результат ЛР2): покладіть у lab05/data/ або вкажіть CAMERA_PARAMS"
    fs = cv2.FileStorage(params_path, cv2.FILE_STORAGE_READ)
    K_cal, dist_cal = fs.getNode("camera_matrix").mat(), fs.getNode("dist_coeffs").mat().ravel()
    cal_w, cal_h = int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())
    fs.release()
    h0, w0 = imL.shape[:2]
    ratio = w0 / cal_w
    assert abs(ratio - h0 / cal_h) < 0.01, (f"Розмір пари {w0}x{h0} не підходить до калібрування {cal_w}x{cal_h} "
                                            f"(інша орієнтація або пропорції). Знімайте так само, як калібрувальні кадри.")
    s = min(1.0, WORK_SIDE / max(h0, w0))
    K = scale_K(K_cal, ratio * s)
    imL, imR = (cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for i in (imL, imR))
    H_W, W_W = imL.shape[:2]
    print(f"  кадр {w0}x{h0} -> робочий {W_W}x{H_W}; параметри камери: {params_path}; fx = {K[0, 0]:.1f} px (робочий розмір); база = {B_MM:.1f} мм")

    # ---- ознаки й зіставлення між кадрами ----
    sift = cv2.SIFT_create()
    gL, gR = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (imL, imR))
    kp1, d1 = sift.detectAndCompute(gL, None)
    kp2, d2 = sift.detectAndCompute(gR, None)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = [p for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2]
    back = {m.queryIdx: m.trainIdx for m in bf.match(d2, d1)}
    good = [m for m, n in fwd if m.distance < 0.75 * n.distance and back.get(m.trainIdx) == m.queryIdx]
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    near_row = np.abs(pts1[:, 1] - pts2[:, 1]) < 0.05 * H_W
    if np.median((pts1[:, 0] - pts2[:, 0])[near_row]) < 0:
        print("  УВАГА: камеру зсунули ліворуч - міняю кадри місцями (left <-> right)")
        imL, imR, gL, gR, pts1, pts2 = imR, imL, gR, gL, pts2, pts1
    print(f"  узгоджених пар ознак між кадрами: {len(good)}")


def build_rectification(use_dist):
    """КРОКИ 3-4 для власної пари. Є дві невідомі: взаємне положення камер (R, T) і чи треба застосовувати дисторсію з ЛР2.
    R і напрям зсуву t оцінюємо за ознаками (істотна матриця + RANSAC, як у ЛР4); довжина зсуву |T| = база, виміряна лінійкою.
    Далі stereoRectify обчислює повороти R1, R2 і нові матриці проєкції P1, P2, після яких відповідні точки лежать в одному рядку."""
    dist_ = dist_cal if use_dist else np.zeros(5)
    p1 = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K, dist_, P=K).reshape(-1, 2)
    p2 = cv2.undistortPoints(pts2.reshape(-1, 1, 2), K, dist_, P=K).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
    inl = mask.ravel() > 0
    _, R, t, _ = cv2.recoverPose(E, p1[inl], p2[inl], K)
    T = (t.ravel() * B_MM).reshape(3, 1)
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K, dist_, K, dist_, (W_W, H_W), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    mapL = cv2.initUndistortRectifyMap(K, dist_, R1, P1, (W_W, H_W), cv2.CV_32FC1)
    mapR = cv2.initUndistortRectifyMap(K, dist_, R2, P2, (W_W, H_W), cv2.CV_32FC1)
    q1 = cv2.undistortPoints(pts1[inl].reshape(-1, 1, 2), K, dist_, R=R1, P=P1).reshape(-1, 2)
    q2 = cv2.undistortPoints(pts2[inl].reshape(-1, 1, 2), K, dist_, R=R2, P=P2).reshape(-1, 2)
    dy, dx = q1[:, 1] - q2[:, 1], q1[:, 0] - q2[:, 0]
    return dict(use_dist=use_dist, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, mapL=mapL, mapR=mapR, dy=dy, dx=dx,
                dy_med=float(np.median(np.abs(dy))), dy_mean=float(np.mean(np.abs(dy))), n=int(inl.sum()))


if VARIANT == 2:
    print("\n=== A-B. Ректифікація ===")
    cands = [build_rectification(False), build_rectification(True)]
    for c in cands:
        ang = np.degrees(np.linalg.norm(cv2.Rodrigues(c["R"])[0]))
        print(f"  дисторсія {'з ЛР2' if c['use_dist'] else 'не застосовується'}: пар {c['n']}, |dy| ректифікованих точок: "
              f"медіана {c['dy_med']:.2f} px, середнє {c['dy_mean']:.2f} px; поворот камер {ang:.2f}°, напрям зсуву T = {np.round(c['T'].ravel() / B_MM, 3)}")
    rect = min(cands, key=lambda c: c["dy_mean"])
    print(f"  обрано: дисторсія {'з ЛР2' if rect['use_dist'] else 'не застосовується'} (менша вертикальна неузгодженість)")
    rectL = cv2.remap(imL, *rect["mapL"], cv2.INTER_LINEAR)
    rectR = cv2.remap(imR, *rect["mapR"], cv2.INTER_LINEAR)
    valid_left = cv2.remap(np.full(imL.shape[:2], 255, np.uint8), *rect["mapL"], cv2.INTER_NEAREST)
    f_px, cx, cy = rect["P1"][0, 0], rect["P1"][0, 2], rect["P1"][1, 2]
    B_MM = -rect["P2"][0, 3] / f_px
    DOFFS = 0.0
    dy = rect["dy"]
    print(f"  вертикальна неузгодженість |yL - yR|: медіана {rect['dy_med']:.2f} px, {100 * np.mean(np.abs(dy) < 1):.0f} % точок < 1 px "
          f"(орієнтир: якщо > 1 px, далі йти немає сенсу)")
    d_pts = rect["dx"]
    d_hi = float(np.percentile(d_pts, 99))
    ND_NEED = int(np.ceil(1.1 * d_hi / 16) * 16)
    print(f"  диспаратність ознак: від {np.percentile(d_pts, 1):.0f} до {d_hi:.0f} px -> numDisparities має бути не менше {ND_NEED}")
    save_csv("a_rectification.csv", ["показник", "значення"], [
        ["дисторсія застосована", int(rect["use_dist"])], ["пар ознак", rect["n"]], ["|dy| медіана, px", round(rect["dy_med"], 3)],
        ["|dy| середнє, px", round(rect["dy_mean"], 3)], ["частка |dy| < 1 px, %", round(100 * float(np.mean(np.abs(dy) < 1)), 1)],
        ["диспаратність 1-й перцентиль, px", round(float(np.percentile(d_pts, 1)), 1)], ["диспаратність 99-й перцентиль, px", round(d_hi, 1)],
        ["база, мм", round(B_MM, 2)], ["f (ректифікована), px", round(float(f_px), 1)]])
    fs = cv2.FileStorage(os.path.join(RES, "stereo_params.yml"), cv2.FILE_STORAGE_WRITE)     # крок 4: зберігаємо Q та ін.
    for k in ("R", "T", "R1", "R2", "P1", "P2", "Q"):
        fs.write(k, np.asarray(rect[k]))
    fs.write("baseline_mm", float(B_MM))
    fs.release()
    # крок 5: візуальна перевірка - горизонтальні лінії через 25 px поверх обох ректифікованих кадрів
    both = np.hstack([rectL, rectR]).copy()
    for y in range(0, both.shape[0], 25):
        cv2.line(both, (0, y), (both.shape[1], y), (0, 255, 255), 1)
    fig = plt.figure(figsize=(16, 6))
    plt.imshow(cv2.cvtColor(both, cv2.COLOR_BGR2RGB))
    plt.title("Ректифіковані кадри: відповідні деталі мають лежати на одній жовтій лінії")
    plt.xlabel("x, піксель (ліворуч - лівий кадр, праворуч - правий)")
    plt.ylabel("y, піксель")
    save_fig(fig, "a_rectified_grid.png")

if VARIANT == 3 and gt is not None and np.isfinite(gt).any():
    ND_NEED = int(np.ceil(1.05 * np.nanpercentile(gt[np.isfinite(gt)], 99) / 16) * 16)
if ND_NEED and max(NUM_DISP_LIST) < ND_NEED:
    NUM_DISP_LIST = tuple(sorted(set(NUM_DISP_LIST) | {ND_NEED}))
    print(f"  УВАГА: діапазон numDisparities із налаштувань замалий для цієї сцени; у сітку додано {ND_NEED}")
gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
gl, gr = gray(rectL), gray(rectR)
H_R, W_R = gl.shape
MAXD = max(NUM_DISP_LIST)
roi = np.zeros((H_R, W_R), bool)
roi[:, MAXD:] = cv2.erode(valid_left, np.ones((15, 15), np.uint8))[:, MAXD:] > 0

# ======================================================================
# 2. ЧАСТИНА C. КАРТИ ДИСПАРАТНОСТІ  (кроки 7-9)
# ======================================================================
def compute_disp(alg, nd, bs, uq):
    """Повертає карту диспаратності в пікселях. OpenCV повертає її помноженою на 16 (дробова частина в 4 бітах),
    тому ділимо на 16.0. Недійсні пікселі мають значення -1."""
    if alg == "BM":
        m = cv2.StereoBM_create(numDisparities=nd, blockSize=bs)
        m.setUniquenessRatio(uq)
        m.setPreFilterCap(31)
        m.setTextureThreshold(10)
        m.setSpeckleWindowSize(100)
        m.setSpeckleRange(2)
        m.setDisp12MaxDiff(1)
    else:
        m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * bs * bs, P2=32 * bs * bs,
                                  disp12MaxDiff=1, uniquenessRatio=uq, speckleWindowSize=100, speckleRange=2, preFilterCap=63)
    return m.compute(gl, gr).astype(np.float32) / 16.0


print("\n=== C. Карти диспаратності: сітка параметрів ===")
rows, maps = [], {}
for alg in ("BM", "SGBM"):
    for nd in NUM_DISP_LIST:
        for bs in BLOCK_LIST:
            for uq in UNIQ_LIST:
                t0 = time.perf_counter()
                d = compute_disp(alg, nd, bs, uq)
                dt = time.perf_counter() - t0
                valid = (d >= 0) & roi
                cov = float(valid.sum() / roi.sum())
                row = [alg, nd, bs, uq, round(100 * cov, 1), round(dt, 2)]
                if gt is not None:
                    both = valid & np.isfinite(gt) & (gt > 0)
                    row.append(round(100 * float(np.mean(np.abs(d[both] - gt[both]) > 1.0)), 1) if both.any() else float("nan"))
                rows.append(row)
                maps[(alg, nd, bs, uq)] = d if (alg, nd, bs, uq) == BEST else None
hdr = ["алгоритм", "numDisparities", "blockSize", "uniquenessRatio", "покриття, %", "час, с"] + (["пікселів з помилкою > 1 px, %"] if gt is not None else [])
save_csv("c_disparity_grid.csv", hdr, rows)
print("  алгоритм  numDisp  блок  унік.  покриття, %  час, с" + ("  помилка >1px, %" if gt is not None else ""))
for r in rows:
    print(f"  {r[0]:8s}  {r[1]:6d}  {r[2]:4d}  {r[3]:5d}  {r[4]:10.1f}  {r[5]:5.2f}" + (f"  {r[6]:14.1f}" if gt is not None else ""))

# вибір найкращої карти
if BEST is None:
    if gt is not None:
        pool = [r for r in rows if r[4] >= 50 and r[6] == r[6]] or rows
        best_row = min(pool, key=lambda r: r[6])
    else:
        best_row = max([r for r in rows if r[0] == "SGBM"], key=lambda r: (r[4], -r[5]))
    BEST = (best_row[0], best_row[1], best_row[2], best_row[3])
    print(f"\n  автовибір найкращої карти: {BEST} (покриття {best_row[4]} %). Подивіться figures/c_disparity_best.png; "
          f"якщо картинка гірша за іншу комбінацію, впишіть її в BEST.")
disp = compute_disp(*BEST)
valid_d = (disp >= 0) & roi

# графік: покриття від blockSize для кожного numDisparities
mid_u = UNIQ_LIST[len(UNIQ_LIST) // 2]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for a, alg in zip(ax, ("BM", "SGBM")):
    for nd in NUM_DISP_LIST:
        pts = [(r[2], r[4]) for r in rows if r[0] == alg and r[1] == nd and r[3] == mid_u]
        a.plot(*zip(*pts), "o-", label=f"numDisparities = {nd}")
    a.set_title(f"{alg}, uniquenessRatio = {mid_u}")
    a.set_xlabel("розмір блока, px")
    a.grid(alpha=.3)
    a.legend()
ax[0].set_ylabel("покриття, % пікселів із дійсною диспаратністю")
save_fig(fig, "c_grid.png")

# крок 9: найкраща карта з кольоровою шкалою й підписом одиниць
show = np.ma.masked_where(~valid_d, disp)
cmap = plt.get_cmap("turbo").copy()
cmap.set_bad("black")
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
ax[0].imshow(cv2.cvtColor(rectL, cv2.COLOR_BGR2RGB))
ax[0].set_title("лівий (ректифікований) кадр")
im = ax[1].imshow(show, cmap=cmap)
ax[1].set_title(f"{BEST[0]}: numDisp {BEST[1]}, блок {BEST[2]}, унік. {BEST[3]} (чорне - немає значення)", fontsize=10)
fig.colorbar(im, ax=ax[1], label="диспаратність, пікселі")
for a in ax:
    a.set_xlabel("x, піксель")
    a.set_ylabel("y, піксель")
save_fig(fig, "c_disparity_best.png")
d_max_map = float(np.percentile(disp[valid_d], 99)) if valid_d.any() else 0
if d_max_map > 0.95 * BEST[1]:
    print(f"  УВАГА: найбільші диспаратності ({d_max_map:.0f}) близькі до numDisparities = {BEST[1]}: найближчі об'єкти можуть бути обрізані - збільшіть діапазон або віддаліть камеру")

# ======================================================================
# 3. ЧАСТИНА D. ГЛИБИНА, ПЕРЕВІРКА, ХМАРА ТОЧОК  (кроки 10-13)
# ======================================================================
print("\n=== D. Глибина ===")


def depth_mm(d):
    """КРОК 10. Z = f·B/(d + doffs): чим більша диспаратність, тим ближче об'єкт. f - у пікселях, B - у мм -> Z у мм."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d + DOFFS > 0, f_px * B_MM / (d + DOFFS), np.nan)


Z = depth_mm(disp)
Z[~valid_d] = np.nan
if VARIANT == 2:
    zq = cv2.reprojectImageTo3D(disp, rect["Q"])[:, :, 2]
    diff = np.abs(zq - Z)[valid_d & (disp > 0)]
    print(f"  перевірка: Z за формулою f·B/d і за reprojectImageTo3D(Q) розходяться максимум на {np.nanmax(diff):.3f} мм")
print(f"  глибина на дійсних пікселях: 1-й перцентиль {np.nanpercentile(Z, 1) / 1000:.2f} м, медіана {np.nanmedian(Z) / 1000:.2f} м, "
      f"99-й перцентиль {np.nanpercentile(Z, 99) / 1000:.2f} м (максимум {np.nanmax(Z) / 1000:.1f} м - зазвичай хибні збіги з диспаратністю ≈ 0)")
print("  Точність за глибиною падає квадратично: dZ ≈ Z²/(f·B)·dd, тобто помилка в 1 px диспаратності на відстані Z дає похибку "
      f"≈ Z²/(f·B) (для Z = 1 м це {1e6 / (f_px * B_MM) * 1:.0f} мм, для Z = 3 м - {9e6 / (f_px * B_MM):.0f} мм)")

if VARIANT == 2:
    # допоміжна картинка з сіткою координат
    fig = plt.figure(figsize=(10, 7.5))
    plt.imshow(cv2.cvtColor(rectL, cv2.COLOR_BGR2RGB))
    plt.grid(color="yellow", alpha=.5)
    plt.xlabel("x, піксель ректифікованого лівого кадру")
    plt.ylabel("y, піксель")
    save_fig(fig, "d_left_coords.png")
    if not OBJECTS:
        print("  OBJECTS порожній: відкрийте figures/d_left_coords.png, виберіть 5-7 об'єктів на різних відстанях, зніміть координати (x, y), "
              "виміряйте відстань рулеткою (від площини телефона по перпендикуляру) і впишіть у OBJECTS на початку файлу; запустіть ще раз.")
    else:
        rows_d = []
        print("  об'єкт              виміряно, м   обчислено, м   похибка, мм   відносна, %")
        for name, (x, y), z_true in OBJECTS:
            d_exp = f_px * B_MM / (z_true * 1000)
            if d_exp > BEST[1] * 0.97:
                print(f"  ({name}: очікувана диспаратність {d_exp:.0f} px >= numDisparities {BEST[1]}: об'єкт поза діапазоном карти)")
            win = disp[max(0, y - 7):y + 8, max(0, x - 7):x + 8]
            ok = win[win >= 0]
            if ok.size < 10:
                print(f"  {name:18s} немає дійсної диспаратності навколо ({x}, {y}) - оберіть текстуровану точку")
                continue
            z_calc = float(depth_mm(np.median(ok))) / 1000.0
            err = (z_calc - z_true) * 1000
            rows_d.append([name, round(z_true, 3), round(z_calc, 3), round(err, 1), round(100 * abs(err) / (z_true * 1000), 1)])
            print(f"  {name:18s} {z_true:10.3f}   {z_calc:12.3f}   {err:11.1f}   {100 * abs(err) / (z_true * 1000):10.1f}")
        if rows_d:
            mae = np.mean([abs(r[3]) for r in rows_d])
            print(f"  середня абсолютна похибка: {mae:.1f} мм; середня відносна: {np.mean([r[4] for r in rows_d]):.1f} %")
            print("  Перевірка: відносна похибка має зростати з відстанню приблизно лінійно (бо абсолютна - квадратично).")
            save_csv("d_distances.csv", ["об'єкт", "виміряно, м", "обчислено, м", "похибка, мм", "відносна похибка, %"], rows_d)
            R_ = np.array([[r[1], r[2], r[4]] for r in rows_d])
            fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
            lim = [0, R_[:, :2].max() * 1.1]
            ax[0].plot(lim, lim, "k--", label="ідеально")
            ax[0].plot(R_[:, 0], R_[:, 1], "o", label="об'єкти")
            ax[0].set_xlabel("виміряно рулеткою, м")
            ax[0].set_ylabel("обчислено зі стереопари, м")
            ax[1].plot(R_[:, 0], R_[:, 2], "o-")
            ax[1].set_xlabel("відстань, м")
            ax[1].set_ylabel("відносна похибка, %")
            for a in ax:
                a.grid(alpha=.3)
            ax[0].legend()
            save_fig(fig, "d_distance_check.png")
    if SIZE_CHECKS:
        print("\n  Перевірка за відомим розміром предметів:")
        print("  предмет             Z за розміром, м   Z зі стереопари, м   відношення   база, що узгодила б, мм")
        rows_s, ratios = [], []
        for name, (xa, ya), (xb, yb), w_mm in SIZE_CHECKS:
            w_px = float(np.hypot(xb - xa, yb - ya))
            z_size = f_px * w_mm / w_px / 1000.0
            xm, ym = int((xa + xb) / 2), int((ya + yb) / 2)
            win = disp[max(0, ym - 7):ym + 8, max(0, xm - 7):xm + 8]
            ok = win[win >= 0]
            if ok.size < 10:
                print(f"  {name:18s} немає дійсної диспаратності в середині предмета ({xm}, {ym})")
                continue
            z_st = float(depth_mm(np.median(ok))) / 1000.0
            ratios.append(z_size / z_st)
            rows_s.append([name, round(z_size, 3), round(z_st, 3), round(z_size / z_st, 2), round(B_MM * z_size / z_st, 1)])
            print(f"  {name:18s} {z_size:14.3f}   {z_st:18.3f}   {z_size / z_st:10.2f}   {B_MM * z_size / z_st:20.1f}")
        if ratios:
            print(f"  медіана відношення Z(розмір)/Z(стерео) = {np.median(ratios):.2f}: якщо ≈ 1, масштаб правильний; "
                  f"якщо стабільно ≈ k для різних предметів, база фактично в k разів більша за {B_MM:.0f} мм (або f неточна)")
            save_csv("d_size_check.csv", ["предмет", "Z за розміром, м", "Z стерео, м", "відношення", "база, що узгодила б, мм"], rows_s)
else:
    # КРОК 13: оцінка за еталоном - частка пікселів із помилкою > 1 px РАЗОМ із покриттям (окремо перше число нічого не означає)
    if gt is not None:
        both = valid_d & np.isfinite(gt) & (gt > 0)
        err_px = np.abs(disp[both] - gt[both])
        print(f"  оцінка за еталоном: покриття {100 * valid_d.sum() / roi.sum():.1f} %, помилка > 1 px у {100 * np.mean(err_px > 1):.1f} % "
              f"пікселів, > 2 px у {100 * np.mean(err_px > 2):.1f} %, середня абсолютна помилка {err_px.mean():.2f} px, медіана {np.median(err_px):.2f} px")
        save_csv("d_gt_eval.csv", ["показник", "значення"], [["покриття, %", round(100 * float(valid_d.sum() / roi.sum()), 1)],
                 ["помилка > 1 px, %", round(100 * float(np.mean(err_px > 1)), 1)], ["помилка > 2 px, %", round(100 * float(np.mean(err_px > 2)), 1)],
                 ["середня абс. помилка, px", round(float(err_px.mean()), 3)], ["медіана, px", round(float(np.median(err_px)), 3)]])
        fig, ax = plt.subplots(1, 2, figsize=(16, 6))
        g = np.ma.masked_where(~np.isfinite(gt), gt)
        ax[0].imshow(g, cmap=cmap, vmin=0, vmax=max(float(np.nanmax(g)), 1))
        ax[0].set_title("еталонна диспаратність")
        e = np.ma.masked_where(~both, np.abs(disp - np.where(np.isfinite(gt), gt, 0)))
        im = ax[1].imshow(e, cmap="magma", vmin=0, vmax=4)
        ax[1].set_title("|D - D_еталон|, чорне - немає значення")
        fig.colorbar(im, ax=ax[1], label="похибка, пікселі")
        for a in ax:
            a.set_xlabel("x, піксель")
            a.set_ylabel("y, піксель")
        save_fig(fig, "d_gt_error.png")
    else:
        print("  еталонної карти (disp0GT.pfm або disp0.pfm) немає - кількісну оцінку пропущено")

# крок 12: хмара точок - відкидаємо недійсні пікселі, обмежуємо діапазон глибин, прибираємо поодинокі точки
ys, xs = np.mgrid[0:H_R:CLOUD_STRIDE, 0:W_R:CLOUD_STRIDE]
z = Z[ys, xs] / 1000.0
keep = np.isfinite(z) & (z > Z_MIN_M) & (z < Z_MAX_M)
xs, ys, z = xs[keep], ys[keep], z[keep]
X = np.stack([(xs - cx) * z / f_px, (ys - cy) * z / f_px, z], 1)
col = cv2.cvtColor(rectL, cv2.COLOR_BGR2RGB)[ys, xs]
n_before = len(X)
if n_before > 20:
    dk = cKDTree(X).query(X, k=9)[0][:, 1:].mean(1)
    ok = dk < dk.mean() + 2 * dk.std()
    X, col = X[ok], col[ok]
print(f"  хмара точок: {n_before} -> {len(X)} після прибирання поодиноких (діапазон {Z_MIN_M}-{Z_MAX_M} м)")
with open(os.path.join(RES, "cloud.ply"), "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for p, c in zip(X, col):
        f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
sub = np.random.default_rng(42).choice(len(X), min(25000, len(X)), replace=False)
fig = plt.figure(figsize=(14, 6))
a1 = fig.add_subplot(1, 2, 1)
a1.scatter(X[sub, 0], X[sub, 2], c=col[sub] / 255.0, s=1)
a1.set_xlabel("X, м")
a1.set_ylabel("Z (глибина), м")
a1.set_title("вигляд зверху")
a2 = fig.add_subplot(1, 2, 2, projection="3d")
a2.scatter(X[sub, 0], X[sub, 2], -X[sub, 1], c=col[sub] / 255.0, s=1)
a2.set_xlabel("X, м")
a2.set_ylabel("Z, м")
a2.set_zlabel("Y (вгору), м")
a2.view_init(elev=15, azim=-70)
a2.set_title("хмара точок (файл results/cloud.ply можна відкрити в MeshLab або CloudCompare)")
save_fig(fig, "d_cloud.png")

# ======================================================================
# 4. ЧАСТИНА E. АНАЛІЗ ПОМИЛОК  (крок 14)
# ======================================================================
print("\n=== E. Де метод помиляється ===")
g32 = gl.astype(np.float32)
local_std = np.sqrt(np.maximum(cv2.boxFilter(g32 * g32, -1, (15, 15)) - cv2.boxFilter(g32, -1, (15, 15)) ** 2, 0))
flat = (local_std < LOW_TEXTURE_STD) & roi
textured = (local_std >= LOW_TEXTURE_STD) & roi
cov_flat = float(valid_d[flat].mean()) if flat.any() else float("nan")
cov_tex = float(valid_d[textured].mean()) if textured.any() else float("nan")
print(f"  однорідні ділянки (std < {LOW_TEXTURE_STD}): {100 * flat.sum() / roi.sum():.1f} % площі, покриття в них {100 * cov_flat:.1f} %")
print(f"  текстуровані ділянки: {100 * textured.sum() / roi.sum():.1f} % площі, покриття в них {100 * cov_tex:.1f} %")
save_csv("e_error_zones.csv", ["зона", "частка площі, %", "покриття, %"],
         [["однорідні", round(100 * float(flat.sum() / roi.sum()), 1), round(100 * cov_flat, 1)],
          ["текстуровані", round(100 * float(textured.sum() / roi.sum()), 1), round(100 * cov_tex, 1)]])
overlay = cv2.cvtColor(rectL, cv2.COLOR_BGR2RGB).copy()
overlay[(~valid_d) & roi & flat] = (0, 120, 255)
overlay[(~valid_d) & roi & textured] = (255, 40, 40)
fig = plt.figure(figsize=(12, 7))
plt.imshow(overlay)
plt.title("Де немає значення: синє - однорідні ділянки, червоне - текстуровані (оклюзії біля меж, блискучі й повторювані поверхні)")
plt.xlabel("x, піксель")
plt.ylabel("y, піксель")
save_fig(fig, "e_error_zones.png")
print("  Позначте на figures/e_error_zones.png і поясніть у звіті: однорідні поверхні (стіна, стіл), повторюваний візерунок, "
      "ліві межі об'єктів (оклюзія: відповідника в іншому кадрі немає), блискучі поверхні (порушення сталості яскравості).")