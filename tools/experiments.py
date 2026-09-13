"""Експерименти для розділу 3: досліджувані залежності та критерії.

Стрижнева теза роботи: сила корекції не є константою — вона залежить
від користувача, від вмісту екрана і від часу. Кожен експеримент
перевіряє одну складову цієї тези і дає рисунок та числову таблицю.

  1. alpha -> розрізнюваність      оптимум існує і різний для різних інтерфейсів
  2. крива Парето                  ціна корекції для нормального зору
  3. метрика                       евклідова відстань у RGB проти CIEDE2000
  4. поріг тесту -> ступінь        персоналізація відновлює параметри спостерігача
  5. час обробки                   CPU проти GPU за роздільностями
  6. часова модуляція              де саме виникає мерехтіння

Критерій розрізнюваності всюди — CIEDE2000 у просторі сприйняття
спостерігача, тобто обидва кольори спершу проходять модель сприйняття.

Запуск:  python tools\\experiments.py [номери експериментів]
"""

import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402

from cvd import color, gpu                                       # noqa: E402
from cvd.screening import CVDStaircase                           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "zapiska", "figures")
STIM_DIR = os.path.join(FIG_DIR, "stimuli")
DATA_DIR = os.path.join(ROOT, "zapiska", "data")

ALPHA_GRID = np.arange(0.0, 2.51, 0.05)
# Пари кольорів, які нормальний спостерігач упевнено розрізняє. У шкалі
# CIEDE2000 одиниця — ледь помітна відмінність, тож 10 означає «явно
# різні кольори»: рятувати варто саме такі пари.
NORMAL_VISIBLE = 10.0
UA_TYPE = {'protan': 'протанопія', 'deutan': 'дейтеранопія',
           'tritan': 'тританопія'}
UA_STIMULUS = {
    'gui_chart': 'Діаграма (6 серій)',
    'gui_status': 'Індикатори станів',
    'gui_code': 'Підсвітка синтаксису',
    'gui_heatmap': 'Теплова карта',
    'gui_form': 'Форма з валідацією',
    'dashboard': 'BI-дашборд',
}

plt.rcParams.update({
    'figure.dpi': 130,
    'font.size': 10,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'axes.spines.top': False,
    'axes.spines.right': False,
})
# Серії в рисунках розрізняються і кольором, і формою маркера: рисунки
# для роботи про колірний зір не мають кодувати дані самим лише кольором.
MARKERS = ['o', 's', '^', 'D', 'v', 'P']


# ---------------------------------------------------------------------------
# Спільні обчислення
# ---------------------------------------------------------------------------
def load_stimuli():
    """Набір інтерфейсних стимулів (BGR)."""
    images = {}
    for name in ('gui_chart', 'gui_status', 'gui_code', 'gui_heatmap',
                 'gui_form'):
        path = os.path.join(STIM_DIR, f"{name}.png")
        if os.path.exists(path):
            images[name] = cv2.imread(path)
    dash = os.path.join(ROOT, "samples", "dashboard.png")
    if os.path.exists(dash):
        images['dashboard'] = cv2.imread(dash)
    if not images:
        raise SystemExit("Немає стимулів — спершу запустіть tools\\stimuli.py")
    return images


def palette_of(image_bgr, k=8, seed=42):
    """Домінантні кольори (RGB 0..1) з відтворюваним k-means."""
    cv2.setRNGSeed(seed)
    return color.dominant_palette(image_bgr, k=k)


def _perceived_lab(palette, cvd_type, severity, matrix=None):
    """Палітра очима спостерігача, у координатах CIELAB."""
    m = color.get_cvd_matrix(cvd_type, severity)
    out = []
    for c in palette:
        rgb = np.clip(c, 0, 1)
        if matrix is not None:
            rgb = np.clip(matrix @ rgb, 0, 1)
        out.append(np.clip(m @ rgb, 0, 1))
    return color.rgb_to_lab(np.array(out))


def visible_pairs(palette):
    """Пари, які впевнено розрізняє нормальний зір (ΔE00 > 10)."""
    lab = color.rgb_to_lab(np.clip(palette, 0, 1))
    pairs = []
    for i in range(len(palette)):
        for j in range(i + 1, len(palette)):
            if color.delta_e_2000(lab[i], lab[j]) > NORMAL_VISIBLE:
                pairs.append((i, j))
    return pairs


def min_perceived(palette, pairs, cvd_type, severity, alpha):
    """Найгірша (мінімальна) сприйнята відстань після корекції D(alpha)."""
    d = color.get_daltonization_matrix(cvd_type, severity, alpha)
    lab = _perceived_lab(palette, cvd_type, severity, matrix=d)
    return min(float(color.delta_e_2000(lab[i], lab[j])) for i, j in pairs)


def distortion_for_normal(palette, cvd_type, severity, alpha):
    """Середнє спотворення кольорів для спостерігача з нормальним зором."""
    d = color.get_daltonization_matrix(cvd_type, severity, alpha)
    before = color.rgb_to_lab(np.clip(palette, 0, 1))
    after = color.rgb_to_lab(np.array([np.clip(d @ np.clip(c, 0, 1), 0, 1)
                                       for c in palette]))
    return float(np.mean([color.delta_e_2000(before[i], after[i])
                          for i in range(len(palette))]))


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"   рисунок -> {path}")


def save_table(rows, header, name):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{name}.csv")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(";".join(header) + "\n")
        for row in rows:
            f.write(";".join(str(v) for v in row) + "\n")
    print(f"   таблиця  -> {path}")


# ---------------------------------------------------------------------------
# Експеримент 1: alpha -> розрізнюваність
# ---------------------------------------------------------------------------
def experiment_alpha(cvd_type='deutan', severity=1.0):
    print("\n1. Залежність розрізнюваності від сили корекції")
    images = load_stimuli()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    rows = []

    for i, (name, image) in enumerate(images.items()):
        palette = palette_of(image)
        pairs = visible_pairs(palette)
        if not pairs:
            continue
        curve = [min_perceived(palette, pairs, cvd_type, severity, a)
                 for a in ALPHA_GRID]
        best = int(np.argmax(curve))
        label = UA_STIMULUS.get(name, name)
        ax.plot(ALPHA_GRID, curve, marker=MARKERS[i % len(MARKERS)],
                markevery=8, markersize=4, linewidth=1.6, label=label)
        ax.plot(ALPHA_GRID[best], curve[best], marker='*', markersize=13,
                color=ax.lines[-1].get_color(), linestyle='none')
        rows.append([label, len(pairs), f"{ALPHA_GRID[best]:.2f}",
                     f"{curve[0]:.2f}", f"{curve[best]:.2f}",
                     f"{curve[best] - curve[0]:+.2f}"])
        print(f"   {label:24s} пар={len(pairs):2d}  "
              f"α*={ALPHA_GRID[best]:.2f}  "
              f"ΔE00: {curve[0]:.2f} -> {curve[best]:.2f}")

    ax.set_xlabel("Сила корекції α")
    ax.set_ylabel("Мінімальна попарна ΔE₀₀ у сприйнятті")
    ax.set_title(f"Розрізнюваність кольорів інтерфейсу залежно від α\n"
                 f"({UA_TYPE[cvd_type]}, ступінь {severity:.1f}; "
                 f"зірочка — оптимум)", fontsize=11)
    ax.legend(fontsize=8.5, loc='best')
    save(fig, "3_7_1_alpha_discriminability")
    save_table(rows, ["Стимул", "Пар", "α*", "ΔE00 при α=0", "ΔE00 при α*",
                      "Приріст"], "3_7_1_alpha_discriminability")
    return rows


# ---------------------------------------------------------------------------
# Експеримент 2: крива компромісу (Парето)
# ---------------------------------------------------------------------------
def experiment_pareto(cvd_type='deutan', severity=1.0):
    print("\n2. Крива компромісу: спотворення проти виграшу")
    images = load_stimuli()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    rows = []

    for i, (name, image) in enumerate(images.items()):
        palette = palette_of(image)
        pairs = visible_pairs(palette)
        if not pairs:
            continue
        gain, cost = [], []
        for a in ALPHA_GRID:
            gain.append(min_perceived(palette, pairs, cvd_type, severity, a))
            cost.append(distortion_for_normal(palette, cvd_type, severity, a))
        label = UA_STIMULUS.get(name, name)
        g, c = np.array(gain), np.array(cost)

        # Недомінований фронт: спотворення зростає з alpha монотонно, а
        # розрізнюваність — ні, тож осмислені лише ті alpha, які дають
        # більший виграш, ніж будь-яке дешевше значення.
        front, best = [], -np.inf
        for k in np.argsort(c):
            if g[k] > best + 1e-9:
                best = g[k]
                front.append(int(k))
        front = np.array(front)

        line, = ax.plot(c[front], g[front], marker=MARKERS[i % len(MARKERS)],
                        markevery=max(1, len(front) // 6), markersize=4,
                        linewidth=1.6, label=label)
        ax.plot(c, g, linewidth=0.7, alpha=0.25, color=line.get_color())

        # Точка зламу — найвіддаленіша від хорди між кінцями фронту:
        # далі кожна одиниця розрізнюваності коштує дедалі більшого
        # спотворення.
        knee = front[0]
        if len(front) >= 3:
            span = np.array([c[front[-1]] - c[front[0]],
                             g[front[-1]] - g[front[0]]], dtype=float)
            norm = np.hypot(*span)
            if norm > 1e-9:
                off = np.stack([c[front] - c[front[0]],
                                g[front] - g[front[0]]])
                dist = np.abs(span[0] * off[1] - span[1] * off[0]) / norm
                knee = front[int(np.argmax(dist))]
        ax.plot(c[knee], g[knee], marker='*', markersize=13,
                color=line.get_color(), linestyle='none')
        rows.append([label, f"{ALPHA_GRID[knee]:.2f}", f"{c[knee]:.2f}",
                     f"{g[knee]:.2f}", f"{g[knee] - g[0]:+.2f}"])
        print(f"   {label:24s} α={ALPHA_GRID[knee]:.2f}  "
              f"спотворення={c[knee]:.1f}  виграш={g[knee] - g[0]:+.1f}")

    ax.set_xlabel("Спотворення для нормального зору, середня ΔE₀₀")
    ax.set_ylabel("Мінімальна попарна ΔE₀₀ у сприйнятті")
    ax.set_title(f"Компроміс «спотворення — виграш» ({UA_TYPE[cvd_type]})\n"
                 f"зірочка — точка, де приріст перестає окупати спотворення",
                 fontsize=11)
    ax.legend(fontsize=8.5, loc='best')
    save(fig, "3_7_2_pareto")
    save_table(rows, ["Стимул", "α у точці зламу", "Спотворення ΔE00",
                      "Розрізнюваність ΔE00", "Приріст"], "3_7_2_pareto")
    return rows


# ---------------------------------------------------------------------------
# Експеримент 3: метрика — евклідова в RGB проти CIEDE2000
# ---------------------------------------------------------------------------
def experiment_metric(cvd_type='deutan', severity=1.0):
    print("\n3. Вплив метрики на обраний оптимум")
    images = load_stimuli()
    rows = []
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    width = 0.38
    names, rgb_opt, lab_opt = [], [], []

    for name, image in images.items():
        palette = palette_of(image)
        pairs = visible_pairs(palette)
        if not pairs:
            continue
        m = color.get_cvd_matrix(cvd_type, severity)

        def min_rgb(alpha):
            d = color.get_daltonization_matrix(cvd_type, severity, alpha)
            seen = [np.clip(m @ np.clip(d @ np.clip(c, 0, 1), 0, 1), 0, 1)
                    for c in palette]
            return min(float(np.linalg.norm(seen[i] - seen[j]))
                       for i, j in pairs)

        curve_rgb = [min_rgb(a) for a in ALPHA_GRID]
        curve_lab = [min_perceived(palette, pairs, cvd_type, severity, a)
                     for a in ALPHA_GRID]
        a_rgb = ALPHA_GRID[int(np.argmax(curve_rgb))]
        a_lab = ALPHA_GRID[int(np.argmax(curve_lab))]
        label = UA_STIMULUS.get(name, name)
        names.append(label)
        rgb_opt.append(a_rgb)
        lab_opt.append(a_lab)
        rows.append([label, f"{a_rgb:.2f}", f"{a_lab:.2f}",
                     f"{a_lab - a_rgb:+.2f}"])
        print(f"   {label:24s} α*(RGB)={a_rgb:.2f}  α*(CIEDE2000)={a_lab:.2f}")

    x = np.arange(len(names))
    ax.bar(x - width / 2, rgb_opt, width, label="евклідова у RGB",
           color="#8C9BAB", edgecolor="#44505E", hatch="//")
    ax.bar(x + width / 2, lab_opt, width, label="CIEDE2000",
           color="#0B6E99", edgecolor="#083F57")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha='right', fontsize=8.5)
    ax.set_ylabel("Оптимальна сила корекції α*")
    ax.set_title("Обраний оптимум залежить від метрики розрізнюваності",
                 fontsize=11)
    ax.legend(fontsize=9)
    save(fig, "3_7_3_metric")
    save_table(rows, ["Стимул", "α* за евклідовою RGB", "α* за CIEDE2000",
                      "Різниця"], "3_7_3_metric")
    return rows


# ---------------------------------------------------------------------------
# Експеримент 4: валідація скринінгу на симульованих спостерігачах
# ---------------------------------------------------------------------------
def simulated_observer(cvd_type, severity, rng, d50=6.0, beta=1.6):
    """Відповідь спостерігача на пробу за психометричною функцією.

    Ймовірність правильного вибору зростає з сприйнятою відстанню між
    ціллю і фоном; 0.25 — рівень випадкового вгадування з чотирьох плям.
    """
    def respond(trial):
        if severity <= 0:
            d = float(color.delta_e_2000(
                color.rgb_to_lab(np.clip(trial['target'], 0, 1)),
                color.rgb_to_lab(np.clip(trial['base'], 0, 1))))
        else:
            d = color.perceived_delta_e(trial['target'], trial['base'],
                                        cvd_type, severity)
        p = 0.25 + 0.75 * (1.0 - np.exp(-((d / d50) ** beta)))
        if rng.random() < p:
            return trial['target_patch']
        wrong = [i for i in range(4) if i != trial['target_patch']]
        return int(rng.choice(wrong))
    return respond


def run_screening(cvd_type, severity, seed):
    """Повний прогін процедури для одного симульованого спостерігача."""
    rng = np.random.default_rng(seed)
    stair = CVDStaircase(rng=np.random.default_rng(seed + 1))
    respond = simulated_observer(cvd_type, severity, rng)
    while True:
        trial = stair.next_trial()
        if stair.answer(respond(trial)) == 'done':
            break
    return stair.result()


def experiment_screening(repeats=12):
    print("\n4. Валідація тесту на симульованих спостерігачах")
    conditions = [('protan', 0.0)] + [(t, s) for t in color.CVD_TYPES
                                      for s in (0.4, 0.7, 1.0)]
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    rows = []
    colours = {'protan': '#D6453F', 'deutan': '#0B6E99', 'tritan': '#7A5AA8'}

    for idx, (cvd_type, severity) in enumerate(conditions):
        recovered, verdict_ok, type_ok = [], 0, 0
        for r in range(repeats):
            got_type, got_sev, _, normal, _ = run_screening(
                cvd_type, severity, seed=1000 * idx + r)
            recovered.append(0.0 if normal else got_sev)
            if severity == 0.0:
                verdict_ok += int(normal)
            else:
                verdict_ok += int(not normal)
                type_ok += int(got_type == cvd_type and not normal)
        mean, std = float(np.mean(recovered)), float(np.std(recovered))
        label = "норма" if severity == 0 else UA_TYPE[cvd_type]
        verdict = 100 * verdict_ok / repeats
        typing = 100 * type_ok / repeats if severity else float('nan')
        rows.append([label, f"{severity:.1f}", f"{mean:.2f}", f"{std:.2f}",
                     f"{verdict:.0f}%",
                     "—" if severity == 0 else f"{typing:.0f}%"])
        print(f"   {label:14s} істинний {severity:.1f} -> "
              f"відновлений {mean:.2f} ± {std:.2f}   "
              f"висновок вірний {verdict:3.0f}%   "
              + ("" if severity == 0 else f"тип вірний {typing:3.0f}%"))

        jitter = (idx % 3 - 1) * 0.012
        ax.errorbar(severity + jitter, mean, yerr=std, fmt=MARKERS[idx % 6],
                    markersize=7, capsize=4, linewidth=1.4,
                    color=colours[cvd_type],
                    label=UA_TYPE[cvd_type] if severity == 0.4 else None)

    ax.plot([0, 1], [0, 1], linestyle='--', linewidth=1.2, color='#8A93A0',
            label="ідеальне відновлення")
    ax.set_xlabel("Істинний ступінь порушення")
    ax.set_ylabel("Ступінь, відновлений тестом")
    ax.set_title(f"Валідація процедури скринінгу\n"
                 f"({repeats} симульованих спостерігачів на умову)",
                 fontsize=11)
    ax.legend(fontsize=9)
    save(fig, "3_7_4_screening")
    save_table(rows, ["Умова", "Істинний ступінь", "Відновлений", "СКВ",
                      "Висновок вірний", "Тип вірний"], "3_7_4_screening")
    return rows


# ---------------------------------------------------------------------------
# Експеримент 5: час обробки, CPU проти GPU
# ---------------------------------------------------------------------------
def experiment_timing(repeats=5):
    print("\n5. Час обробки кадру: CPU проти GPU")
    sizes = [("HD 1280×720", 1280, 720), ("FHD 1920×1080", 1920, 1080),
             ("4K 3840×2160", 3840, 2160)]
    matrix = color.to_bgr(color.get_daltonization_matrix('deutan', 1.0, 1.0))
    rows, labels, cpu_ms, gpu_ms = [], [], [], []

    for label, w, h in sizes:
        frame = np.random.default_rng(0).integers(
            0, 255, (h, w, 3), dtype=np.uint8)

        t = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            f = frame.astype(np.float32).reshape(-1, 3) @ matrix.T
            np.clip(f, 0, 255, out=f)
            _ = f.reshape(frame.shape).astype(np.uint8)
            t.append((time.perf_counter() - t0) * 1000)
        cpu = float(np.median(t))

        gpu_time = float('nan')
        if gpu.CUPY_AVAILABLE and gpu.CVD_KERNEL is not None:
            cp = gpu.cp
            src = cp.empty((h, w, 3), cp.uint8)
            dst = cp.empty((h, w, 3), cp.uint8)
            src.set(frame)
            gpu.cvd_kernel_apply(src, dst, matrix, w * h)
            cp.cuda.Stream.null.synchronize()
            t = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                src.set(frame)
                gpu.cvd_kernel_apply(src, dst, matrix, w * h)
                out = cp.asnumpy(dst)
                cp.cuda.Stream.null.synchronize()
                t.append((time.perf_counter() - t0) * 1000)
            gpu_time = float(np.median(t))
            del src, dst

        speedup = cpu / gpu_time if gpu_time == gpu_time else float('nan')
        rows.append([label, f"{cpu:.1f}", f"{gpu_time:.1f}",
                     f"{speedup:.1f}×", f"{1000 / gpu_time:.0f}"])
        labels.append(label)
        cpu_ms.append(cpu)
        gpu_ms.append(gpu_time)
        print(f"   {label:16s} CPU {cpu:8.1f} мс   GPU {gpu_time:6.1f} мс   "
              f"прискорення {speedup:4.1f}×   {1000 / gpu_time:.0f} к/с")

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(labels))
    ax.bar(x - 0.19, cpu_ms, 0.38, label="CPU", color="#8C9BAB",
           edgecolor="#44505E", hatch="//")
    ax.bar(x + 0.19, gpu_ms, 0.38, label="GPU (CUDA-ядро)", color="#0B6E99",
           edgecolor="#083F57")
    for i, (c, g) in enumerate(zip(cpu_ms, gpu_ms)):
        ax.text(i - 0.19, c, f"{c:.0f}", ha='center', va='bottom', fontsize=9)
        ax.text(i + 0.19, g, f"{g:.1f}", ha='center', va='bottom', fontsize=9)
    ax.axhline(1000 / 30, linestyle='--', linewidth=1.2, color='#C0392B')
    ax.text(len(labels) - 0.5, 1000 / 30 * 1.06, "межа 30 к/с", fontsize=9,
            color='#C0392B', ha='right')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Час обробки кадру, мс")
    ax.set_yscale('log')
    ax.set_title("Час матричного перетворення кадру за роздільностями",
                 fontsize=11)
    ax.legend(fontsize=9)
    save(fig, "3_7_5_timing")
    save_table(rows, ["Роздільність", "CPU, мс", "GPU, мс", "Прискорення",
                      "к/с на GPU"], "3_7_5_timing")
    return rows


# ---------------------------------------------------------------------------
# Експеримент 6: часова модуляція
# ---------------------------------------------------------------------------
def experiment_modulation(cvd_type='deutan', severity=1.0, amp=0.5):
    print("\n6. Часова модуляція: де виникає мерехтіння")
    images = load_stimuli()
    palette = np.vstack([palette_of(img) for img in images.values()])
    m = color.get_cvd_matrix(cvd_type, severity)
    s = color.get_error_shift_matrix(cvd_type)

    errors, swings = [], []
    for c in palette:
        rgb = np.clip(c, 0, 1)
        # Величина втраченої інформації: те, що модель сприйняття «з'їдає».
        err = float(np.linalg.norm(s @ ((np.eye(3, dtype=np.float32) - m)
                                        @ rgb)))
        lo = color.get_daltonization_matrix(cvd_type, severity,
                                            max(0.0, 1.0 - amp)) @ rgb
        hi = color.get_daltonization_matrix(cvd_type, severity,
                                            1.0 + amp) @ rgb
        seen_lo = np.clip(m @ np.clip(lo, 0, 1), 0, 1)
        seen_hi = np.clip(m @ np.clip(hi, 0, 1), 0, 1)
        swing = float(color.delta_e_2000(color.rgb_to_lab(seen_lo),
                                         color.rgb_to_lab(seen_hi)))
        errors.append(err)
        swings.append(swing)

    errors, swings = np.array(errors), np.array(swings)
    corr = float(np.corrcoef(errors, swings)[0, 1])
    fit = np.polyfit(errors, swings, 1)
    print(f"   кольорів у вибірці: {len(errors)}")
    print(f"   кореляція «величина помилки — розмах мерехтіння»: r = {corr:.3f}")

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.scatter(errors, swings, s=26, color="#0B6E99", edgecolor="#083F57",
               linewidth=0.5, alpha=0.85)
    xs = np.linspace(errors.min(), errors.max(), 50)
    ax.plot(xs, np.polyval(fit, xs), linestyle='--', linewidth=1.6,
            color="#C0392B", label=f"лінійна апроксимація, r = {corr:.3f}")
    ax.set_xlabel("Величина втраченої інформації ‖S·(I−M)·x‖")
    ax.set_ylabel("Розмах мерехтіння у сприйнятті, ΔE₀₀")
    ax.set_title(f"Часова модуляція діє саме на сплутані кольори\n"
                 f"({UA_TYPE[cvd_type]}, амплітуда α ± {amp})", fontsize=11)
    ax.legend(fontsize=9)
    save(fig, "3_7_6_modulation")
    save_table([[f"{e:.4f}", f"{s_:.2f}"] for e, s_ in zip(errors, swings)],
               ["Помилка", "Розмах ΔE00"], "3_7_6_modulation")
    return corr


EXPERIMENTS = {
    '1': experiment_alpha,
    '2': experiment_pareto,
    '3': experiment_metric,
    '4': experiment_screening,
    '5': experiment_timing,
    '6': experiment_modulation,
}


def main():
    wanted = sys.argv[1:] or list(EXPERIMENTS)
    for key in wanted:
        if key not in EXPERIMENTS:
            print(f"Немає експерименту {key}")
            continue
        EXPERIMENTS[key]()
    print(f"\nГотово. Рисунки: {FIG_DIR}\n         Таблиці: {DATA_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
