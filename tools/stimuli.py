"""Генератор тестових стимулів — елементів графічних інтерфейсів.

Темa роботи стосується саме GUI, тому вибірка для експериментів має
складатися з інтерфейсних зображень, а не з фотографій: дашборд,
категорійна діаграма, індикатори станів, підсвітка синтаксису та
послідовна теплова карта. Фотографія лишається одним класом для
контрасту.

Запуск:  python tools\\stimuli.py
"""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "zapiska", "figures", "stimuli")

W, H = 960, 640
BG = (247, 248, 250)
INK = (26, 30, 38)
MUTED = (110, 120, 134)

# Палітри, типові для ділових інтерфейсів: саме вони й створюють
# проблему, бо серії розрізняються тільки відтінком.
SERIES = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14),
          (148, 103, 189), (140, 86, 75)]
STATUS = {'ok': (46, 160, 67), 'warn': (219, 158, 22), 'err': (209, 55, 45)}


def _font(size, bold=False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    for path in (os.path.join(os.environ.get("WINDIR", "C:\\Windows"),
                              "Fonts", name),
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _card(d, x, y, w, h, radius=10):
    d.rounded_rectangle([x, y, x + w, y + h], radius, fill=(255, 255, 255),
                        outline=(223, 227, 233))


def chart_categorical():
    """Лінійна діаграма на шість серій — класичний випадок плутанини."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _card(d, 40, 40, W - 80, H - 80)
    d.text((70, 68), "Динаміка показників за регіонами", font=_font(22, True),
           fill=INK)

    x0, y0, x1, y1 = 90, 130, W - 90, H - 150
    for i in range(5):
        y = y0 + i * (y1 - y0) / 4
        d.line([x0, y, x1, y], fill=(235, 238, 242), width=1)

    rng = np.random.default_rng(7)
    for i, colour in enumerate(SERIES):
        pts = []
        value = rng.uniform(0.3, 0.7)
        for j in range(13):
            value = np.clip(value + rng.normal(0, 0.07), 0.05, 0.95)
            pts.append((x0 + j * (x1 - x0) / 12, y1 - value * (y1 - y0)))
        d.line(pts, fill=colour, width=4, joint="curve")
        for p in pts:
            d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=colour)

    # Легенда кодує серії ЛИШЕ кольором — так найчастіше і буває
    lx, ly = 90, H - 120
    for i, colour in enumerate(SERIES):
        cx = lx + (i % 3) * 260
        cy = ly + (i // 3) * 34
        d.rounded_rectangle([cx, cy, cx + 26, cy + 14], 4, fill=colour)
        d.text((cx + 36, cy - 3), f"Регіон {i + 1}", font=_font(17),
               fill=MUTED)
    return img


def status_indicators():
    """Панель станів: зелений / жовтий / червоний на плитках і бейджах."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((44, 36), "Стан сервісів", font=_font(24, True), fill=INK)

    names = ["Платіжний шлюз", "База даних", "Черга повідомлень",
             "Кеш", "Сховище файлів", "Пошук", "Автентифікація",
             "Планувальник", "Аналітика"]
    states = ['ok', 'ok', 'warn', 'ok', 'err', 'ok', 'warn', 'ok', 'err']
    labels = {'ok': "Працює", 'warn': "Затримки", 'err': "Збій"}

    for i, (name, st) in enumerate(zip(names, states)):
        x = 44 + (i % 3) * 296
        y = 90 + (i // 3) * 130
        _card(d, x, y, 272, 106)
        d.ellipse([x + 20, y + 24, x + 44, y + 48], fill=STATUS[st])
        d.text((x + 58, y + 26), name, font=_font(18, True), fill=INK)
        d.rounded_rectangle([x + 58, y + 60, x + 58 + 108, y + 86], 13,
                            fill=STATUS[st])
        d.text((x + 72, y + 64), labels[st], font=_font(15),
               fill=(255, 255, 255))

    d.text((44, H - 60), "Червоний — збій, жовтий — затримки, "
                         "зелений — норма", font=_font(17), fill=MUTED)
    return img


def code_syntax():
    """Редактор коду: підсвітка синтаксису — теж колірне кодування."""
    img = Image.new("RGB", (W, H), (30, 33, 39))
    d = ImageDraw.Draw(img)
    mono = _font(19)
    kw, fn, st, num, com, txt = ((198, 120, 221), (97, 175, 239),
                                 (152, 195, 121), (209, 154, 102),
                                 (92, 99, 112), (171, 178, 191))
    lines = [
        [("def ", kw), ("apply_correction", fn), ("(frame, alpha", txt),
         ("=", kw), ("1.0", num), ("):", txt)],
        [("    ", txt), ('"""Дальтонізація кадру."""', st)],
        [("    ", txt), ("# матриця залежить від типу порушення", com)],
        [("    ", txt), ("matrix ", txt), ("= ", kw),
         ("build_matrix", fn), ("(cvd_type, ", txt), ("1.0", num),
         (", alpha)", txt)],
        [("    ", txt), ("if ", kw), ("gpu_available", fn), (":", txt)],
        [("        ", txt), ("return ", kw), ("transform_gpu", fn),
         ("(frame, matrix)", txt)],
        [("    ", txt), ("return ", kw), ("transform_cpu", fn),
         ("(frame, matrix)", txt)],
        [],
        [("errors ", txt), ("= ", kw), ("[]", txt),
         ("  # накопичувач помилок", com)],
        [("for ", kw), ("index, value ", txt), ("in ", kw),
         ("enumerate", fn), ("(samples):", txt)],
        [("    ", txt), ("if ", kw), ("value ", txt), ("> ", kw),
         ("255", num), (":", txt)],
        [("        ", txt), ("errors.", txt), ("append", fn),
         ("(index)", txt)],
    ]
    for row, parts in enumerate(lines):
        y = 40 + row * 34
        d.text((44, y), f"{row + 1:>3}", font=mono, fill=(92, 99, 112))
        x = 100
        for text, colour in parts:
            d.text((x, y), text, font=mono, fill=colour)
            x += int(d.textlength(text, font=mono))
    return img


def heat_map():
    """Теплова карта з послідовною палітрою червоний → зелений."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((44, 36), "Завантаженість за годинами", font=_font(24, True),
           fill=INK)
    rng = np.random.default_rng(3)
    cols, rows = 24, 7
    cw, ch = (W - 120) / cols, 54
    for r in range(rows):
        for c in range(cols):
            v = float(np.clip(rng.beta(2, 2) + 0.25 * np.sin(c / 3), 0, 1))
            colour = (int(40 + 190 * v), int(180 - 120 * v), int(70 - 20 * v))
            x, y = 60 + c * cw, 100 + r * ch
            d.rounded_rectangle([x, y, x + cw - 4, y + ch - 6], 3,
                                fill=colour)
    for i in range(6):
        v = i / 5
        colour = (int(40 + 190 * v), int(180 - 120 * v), int(70 - 20 * v))
        d.rectangle([60 + i * 60, H - 70, 120 + i * 60, H - 44], fill=colour)
    d.text((60, H - 36), "менше", font=_font(16), fill=MUTED)
    d.text((330, H - 36), "більше", font=_font(16), fill=MUTED)
    return img


def form_validation():
    """Форма з підсвіткою помилкових полів — колір як єдиний сигнал."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _card(d, 60, 50, W - 120, H - 100)
    d.text((96, 82), "Реєстрація користувача", font=_font(24, True), fill=INK)

    fields = [("Прізвище та ім'я", "Щолкін Михайло", 'ok'),
              ("Електронна пошта", "mykhailo@example", 'err'),
              ("Телефон", "+380 (00) 000-00-00", 'ok'),
              ("Пароль", "••••••", 'warn'),
              ("Підтвердження пароля", "••••••••", 'err')]
    notes = {'ok': "", 'warn': "пароль надто короткий",
             'err': "перевірте значення"}
    for i, (label, value, st) in enumerate(fields):
        y = 140 + i * 92
        d.text((96, y), label, font=_font(17), fill=MUTED)
        colour = STATUS[st] if st != 'ok' else (205, 210, 217)
        d.rounded_rectangle([96, y + 26, W - 96, y + 68], 8,
                            fill=(255, 255, 255), outline=colour, width=3)
        d.text((112, y + 36), value, font=_font(18), fill=INK)
        if notes[st]:
            d.text((W - 96 - int(d.textlength(notes[st], font=_font(15))) - 14,
                    y + 72), notes[st], font=_font(15), fill=STATUS[st])
    return img


GENERATORS = {
    'gui_chart': chart_categorical,
    'gui_status': status_indicators,
    'gui_code': code_syntax,
    'gui_heatmap': heat_map,
    'gui_form': form_validation,
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, fn in GENERATORS.items():
        path = os.path.join(OUT_DIR, f"{name}.png")
        fn().save(path)
        print(f"  {name:14s} -> {path}")
    print(f"\nЗбережено {len(GENERATORS)} стимулів у {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
