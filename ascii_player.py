"""ascii_player.py — превращает видео в живой цветной ASCII-арт в терминале.

Идея из ролика @pythonascii: кадр уменьшается до сетки знакомест, яркость
выбирает символ, цвет берётся из самого пикселя (24-битный ANSI), а контуры
подчёркиваются направленными глифами  -  \\  |  /.

Яркие участки кадра (лампы, неон, блики) светятся: глифы становятся ярче и
жирнее, а вокруг них появляется ореол того же цвета, что и сам символ.
Свечение плавно разгорается и затухает, а соседние символы не подсвечиваются.

Требования:
    pip install numpy opencv-python

Запуск:
    python ascii_player.py video.mp4
    python ascii_player.py video.mp4 --mode blocks --width 140
    python ascii_player.py --camera
    python ascii_player.py --demo

Клавиши:
    q, Esc    выйти
    Space     пауза / продолжить
    <- ->     перемотка на 5 с (на паузе — на 1 кадр)
    b         режим ▀-блоков (2 пикселя на знакоместо) / ASCII
    c         цвет выключить / включить
    e         сила контуров: 0 -> 1 -> 2
    t         подсветка фона в ASCII-режиме
    g         свечение: 0 -> 1 -> 2 (яркие участки кадра)
    n         яркое / натуральное свечение
    + / -     насыщенность
    [ / ]     скорость воспроизведения
    r         начать сначала

Подсказка для Windows: используйте Windows Terminal или PowerShell 7.
Если символы выглядят кракозябрами в старом conhost — выполните chcp 65001.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

# Длинная градиентная линейка: от пустого (тёмного) к плотному (светлому).
RAMP_DEFAULT = (
    " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
)

# Свечение: насколько ярким должен быть пиксель, чтобы считаться источником
# света, насколько он должен быть ярче фона и с какого уровня включать
# жирный глиф. Ореол есть только у самих светящихся символов.
GLOW_THRESHOLD = 0.45
GLOW_MARGIN = 0.07
GLOW_CORE = 0.65
GLOW_AURA = 0.30

# Кириллическая раскладка -> те же клавиши.
RU_KEYS = {
    "й": "q",
    "с": "c",
    "у": "e",
    "е": "t",
    "и": "b",
    "к": "r",
    "х": "[",
    "ъ": "]",
    "п": "g",
    "т": "n",
    "=": "+",
    "_": "-",
}
ARROWS_WIN = {"H": "up", "P": "down", "K": "left", "M": "right"}


@dataclass
class Settings:
    mode: str = "ascii"  # "ascii" | "blocks"
    color: bool = True
    saturation: float = 1.35
    edges: float = 1.0  # 0 = выкл, 1 = обычные, 2 = максимальные
    bg_tint: float = 0.0  # подсветка фона в ASCII-режиме
    glow: float = 1.0  # 0 = выкл, 1 = мягкое, 2 = сильное
    neon: bool = True  # яркие оттенки свечения (цвет символа)
    gamma: float = 0.8
    ramp: str = RAMP_DEFAULT
    speed: float = 1.0
    loop: bool = True


def _gamma_lut(gamma: float) -> np.ndarray | None:
    if abs(gamma - 1.0) < 1e-3:
        return None
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip((x**gamma) * 255.0, 0, 255).astype(np.uint8).reshape(256, 1)


def _pool_max(img: np.ndarray, cols: int, height: int) -> np.ndarray:
    """Пик по клетке: тонкие яркие линии не теряются при сжатии.

    Расширяем яркие точки на полклетки и усредняем: так тонкая линия
    не теряется при сжатии, а сетка остаётся ровной.
    """
    h, w = img.shape[:2]
    kh = max(1, h // height // 2)
    kw = max(1, w // cols // 2)
    if kh > 1 or kw > 1:
        img = cv2.dilate(img, np.ones((kh, kw), np.uint8))
    return cv2.resize(img, (cols, height), interpolation=cv2.INTER_AREA)


class Renderer:
    """Преобразует BGR-кадр в сетку глифов + упакованные RGB-цвета."""

    def __init__(
        self,
        cols: int,
        rows: int,
        settings: Settings,
        origin: tuple[int, int] = (0, 0),
    ) -> None:
        self.s = settings
        self.cols = max(1, cols)
        self.rows = max(1, rows)
        self.x0 = max(0, origin[0])
        self.y0 = max(0, origin[1])
        self.ramp = np.array(list(settings.ramp), dtype="<U1")
        if self.ramp.size < 2:
            raise ValueError("--ramp должен содержать хотя бы 2 символа")
        self.lut = _gamma_lut(settings.gamma)
        self.edge_glyphs = np.array(["-", "\\", "|", "/"], dtype="<U1")
        self.prev: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.cur_fg = -1
        self.cur_bg = -1
        self.cur_bold = False
        self._glow_prev: np.ndarray | None = None

    @staticmethod
    def _pack(rgb: np.ndarray) -> np.ndarray:
        rgb = np.clip(rgb, 0, 255).astype(np.int32)
        return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]

    @staticmethod
    def _sgr(kind: str, color: int) -> str:
        code = 38 if kind == "f" else 48
        r = (color >> 16) & 255
        g = (color >> 8) & 255
        b = color & 255
        return f"\x1b[{code};2;{r};{g};{b}m"

    def invalidate(self) -> None:
        """Следующий draw() перерисует весь экран."""
        self.prev = None
        self._glow_prev = None

    def _emissive(self, val: np.ndarray) -> np.ndarray:
        """Карта источников света: 0 — обычная клетка, 1 — яркое свечение.

        Светится только то, что заметно ярче локального фона. Мягкие
        пороги и лёгкое размытие дают плавные переходы без «дрожания».
        """
        small = min(self.cols, val.shape[0])
        sigma_bg = max(2.0, small * 0.12)
        k_bg = int(sigma_bg * 3.0) | 1
        local = cv2.GaussianBlur(
            val, (k_bg, k_bg), sigma_bg, borderType=cv2.BORDER_REPLICATE
        )
        bright = np.clip((val - GLOW_THRESHOLD) / (1.0 - GLOW_THRESHOLD), 0.0, 1.0)
        contrast = np.clip((val - local) / GLOW_MARGIN, 0.0, 1.0)
        hot = bright * contrast

        # Соседние клетки не должны светиться: слабые отблески гасим
        # плавным порогом, а не жёсткой маской.
        sigma = max(0.6, small * 0.015)
        k = int(sigma * 3.0) | 1
        hot = cv2.GaussianBlur(hot, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)
        t = np.clip((hot - 0.10) / 0.45, 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

    def _smooth_glow(self, hot: np.ndarray) -> np.ndarray:
        """Сглаживание во времени: вспыхивает быстро, гаснет плавно."""
        prev = self._glow_prev
        if prev is None or prev.shape != hot.shape:
            self._glow_prev = hot
            return hot
        # Разные скорости для разгорания и затухания — как у люминофора.
        alpha = np.where(hot > prev, 0.55, 0.25).astype(np.float32)
        prev += alpha * (hot - prev)
        return prev

    @staticmethod
    def _glow_rgb(rgb: np.ndarray) -> np.ndarray:
        """Самый яркий вариант того же оттенка: цвет символа не подменяем."""
        v = rgb.max(axis=-1, keepdims=True)
        return np.clip(rgb * (255.0 / np.maximum(v, 1.0)), 0.0, 255.0)

    def _glow_color(self, rgb: np.ndarray) -> np.ndarray:
        """Цвет свечения: ярче в своём оттенке или мягче к белому."""
        if self.s.neon:
            return self._glow_rgb(rgb)
        return np.clip(rgb + (255.0 - rgb) * 0.5, 0.0, 255.0)

    def convert(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s = self.s
        use_blocks = s.mode == "blocks" and s.color
        height = self.rows * 2 if use_blocks else self.rows

        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        img = cv2.resize(frame, (self.cols, height), interpolation=cv2.INTER_AREA)
        if self.lut is not None:
            img = cv2.LUT(img, self.lut)

        # «Яркость» для поиска источников света берём по пику клетки:
        # тонкая яркая линия при усреднении почти исчезает, но светится
        # она не хуже большой лампы. Максимум канала — чтобы неон любого
        # цвета считался ярким, даже если его светимость (luma) невелика.
        peak = _pool_max(frame, self.cols, height)
        if self.lut is not None:
            peak = cv2.LUT(peak, self.lut)
        base_val = peak.max(axis=-1).astype(np.float32) / 255.0

        if s.color and abs(s.saturation - 1.0) > 1e-3:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * s.saturation, 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        rgb = img[..., ::-1].astype(np.float32)
        lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0

        # Свечение: ищем только реальные источники света. Карта горячих
        # клеток сглаживается во времени, поэтому свет не «дрожит».
        glow = None
        if s.glow > 0:
            hot = self._emissive(base_val)
            # 1 — мягкое свечение, 2 — сильнее (плавно поднимаем середину).
            hot = hot ** (1.0 / min(max(s.glow, 0.5), 2.0))
            glow = self._smooth_glow(hot)
        else:
            self._glow_prev = None

        # Режим полублоков: один символ = два пикселя по вертикали.
        if use_blocks:
            glyph = np.full((self.rows, self.cols), "▀", dtype="<U1")
            bold = (
                glow[0::2] > GLOW_CORE
                if glow is not None
                else np.zeros((self.rows, self.cols), dtype=bool)
            )
            if glow is not None:
                glow_color = self._glow_color(rgb)
                g = glow[..., None]
                rgb = np.clip(rgb + (glow_color - rgb) * (g * 0.7), 0.0, 255.0)
            return glyph, self._pack(rgb[0::2]), self._pack(rgb[1::2]), bold

        n = len(self.ramp)
        idx = np.clip((lum * (n - 1) + 0.5).astype(np.int32), 0, n - 1)
        glyph = self.ramp[idx]

        # Направленные глифы по градиенту — «карандашный» контур.
        if s.edges > 0:
            gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy) / 4.0
            ang = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
            sel = self.edge_glyphs[(((ang + 22.5) % 180.0) // 45.0).astype(np.int32)]
            mask = (mag > (0.8 - 0.6 * min(s.edges, 2.0))) & (lum > 0.12)
            glyph = np.where(mask, sel, glyph)

        glyph = np.where(lum < 0.06, " ", glyph)
        blank = glyph == " "

        # Яркое ядро рисуем жирным — терминал делает такие глифы светлее.
        if glow is not None:
            bold = (glow > GLOW_CORE) & ~blank
        else:
            bold = np.zeros(glyph.shape, dtype=bool)

        if not s.color:
            none = np.full(glyph.shape, -1, dtype=np.int32)
            return glyph, none, none, bold

        # Цвет символа не подменяем: свечение — тот же оттенок, только ярче.
        base = self._glow_rgb(rgb)
        boosted = rgb * 0.4 + base * 0.6
        glow_color = self._glow_color(rgb)
        if glow is not None:
            g = glow[..., None]
            boosted = np.clip(boosted + (glow_color - boosted) * (g * 0.7), 0.0, 255.0)
        fg = self._pack(boosted)

        if s.bg_tint > 0:
            bg = self._pack(rgb * min(max(s.bg_tint, 0.0), 1.0))
        else:
            bg = np.full(glyph.shape, -1, dtype=np.int32)

        # Ореол — только у светящихся символов и ровно их цвета.
        if glow is not None:
            aura = np.clip(glow * GLOW_AURA, 0.0, 0.40)[..., None]
            aura_bg = self._pack(boosted * aura)
            lit = (~blank) & (glow > 0.05)
            bg = np.where(lit, np.maximum(bg, aura_bg), bg).astype(np.int32)

        fg = np.where(blank, np.int32(-1), fg).astype(np.int32)
        return glyph, fg, bg, bold

    def draw(self, grid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> int:
        """Пишет в stdout только изменившиеся клетки. Возвращает число байт."""
        glyph, fg, bg, bold = grid
        prev = self.prev
        out: list[str] = []
        self.cur_fg = -1
        self.cur_bg = -1
        self.cur_bold = False

        for y in range(self.rows):
            if prev is None:
                idxs = np.arange(self.cols)
            else:
                changed = (
                    (glyph[y] != prev[0][y])
                    | (fg[y] != prev[1][y])
                    | (bg[y] != prev[2][y])
                    | (bold[y] != prev[3][y])
                )
                idxs = np.flatnonzero(changed)
            if idxs.size == 0:
                continue

            # Склеиваем соседние изменения в отрезки, чтобы меньше двигать курсор.
            segments: list[tuple[int, int]] = []
            start = last = int(idxs[0])
            for i in idxs[1:]:
                i = int(i)
                if i - last > 6:
                    segments.append((start, last))
                    start = i
                last = i
            segments.append((start, last))

            for a, b in segments:
                out.append(f"\x1b[{self.y0 + y + 1};{self.x0 + a + 1}H")
                for x in range(a, b + 1):
                    f = int(fg[y, x])
                    k = int(bg[y, x])
                    bl = bool(bold[y, x])
                    if bl != self.cur_bold:
                        out.append("\x1b[1m" if bl else "\x1b[22m")
                        self.cur_bold = bl
                    if k != self.cur_bg:
                        out.append(self._sgr("b", k) if k >= 0 else "\x1b[49m")
                        self.cur_bg = k
                    if f != self.cur_fg:
                        out.append(self._sgr("f", f) if f >= 0 else "\x1b[39m")
                        self.cur_fg = f
                    out.append(glyph[y, x])

        self.prev = (glyph.copy(), fg.copy(), bg.copy(), bold.copy())
        if not out:
            return 0
        # Сброс перед кадром: после него известное состояние SGR — «по умолчанию».
        payload = "\x1b[0m" + "".join(out)
        sys.stdout.write(payload)
        sys.stdout.flush()
        return len(payload)


def _enable_ansi() -> None:
    """Включает VT-последовательности в консоли Windows 10+."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        for handle_id in (-11, -12):  # stdout, stderr
            handle = kernel32.GetStdHandle(handle_id)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except (AttributeError, ImportError, OSError, TypeError):
        return


def _parse_unix_keys(data: bytes) -> list[str]:
    keys: list[str] = []
    i, n = 0, len(data)
    while i < n:
        b = data[i]
        if b == 0x1B and i + 2 < n and data[i + 1 : i + 2] == b"[":
            keys.append(
                {b"A": "up", b"B": "down", b"C": "right", b"D": "left"}.get(
                    data[i + 2 : i + 3], "esc"
                )
            )
            i += 3
            continue
        if b == 0x1B:
            keys.append("esc")
            i += 1
            continue
        if b < 0x80:
            keys.append(chr(b))
            i += 1
            continue
        for length in (2, 3, 4):
            try:
                ch = data[i : i + length].decode("utf-8")
            except UnicodeDecodeError:
                continue
            if ch:
                keys.append(ch)
                i += length
                break
        else:
            i += 1
    return keys


class Terminal:
    """Alt-screen, спрятанный курсор и неблокирующее чтение клавиш."""

    def __init__(self) -> None:
        self.is_windows = os.name == "nt"
        self._active = False
        self._msvcrt = None
        self._old_tty = None

    def __enter__(self) -> Terminal:  # noqa: PYI034 - Self требует Python 3.11+
        _enable_ansi()
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass
        self._active = bool(sys.stdout.isatty())
        if self._active:
            sys.stdout.write("\x1b[?1049h\x1b[2J\x1b[H\x1b[?25l")
            sys.stdout.flush()
        if sys.stdin.isatty():
            if self.is_windows:
                import msvcrt

                self._msvcrt = msvcrt
            else:
                import termios
                import tty

                fd = sys.stdin.fileno()
                self._old_tty = termios.tcgetattr(fd)
                tty.setcbreak(fd)
        return self

    def __exit__(self, *exc_info) -> bool:
        try:
            if self._old_tty is not None:
                import termios

                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_tty)
        finally:
            if self._active:
                sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
                sys.stdout.flush()
        return False

    def size(self) -> tuple[int, int]:
        size = shutil.get_terminal_size(fallback=(120, 40))
        return size.columns, size.lines

    def clear(self) -> None:
        if self._active:
            sys.stdout.write("\x1b[2J\x1b[H")
            sys.stdout.flush()

    def title(self, text: str) -> None:
        if self._active:
            sys.stdout.write(f"\x1b]0;{text}\x07")
            sys.stdout.flush()

    def read_keys(self) -> list[str]:
        keys: list[str] = []
        if self.is_windows and self._msvcrt is not None:
            m = self._msvcrt
            while m.kbhit():
                ch = m.getwch()
                if ch in ("\x00", "\xe0"):
                    keys.append(ARROWS_WIN.get(m.getwch(), ""))
                elif ch == "\x1b":
                    keys.append("esc")
                else:
                    keys.append(ch)
        elif self._old_tty is not None:
            import select

            fd = sys.stdin.fileno()
            data = b""
            while select.select([fd], [], [], 0)[0]:
                chunk = os.read(fd, 64)
                if not chunk:
                    break
                data += chunk
            keys.extend(_parse_unix_keys(data))
        return [k for k in keys if k]


class VideoSource:
    can_loop = True
    live = False

    def __init__(self, path: str) -> None:
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"не удалось открыть видео: {path}")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if 1.0 <= fps <= 240.0 else 30.0
        self.frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.duration = self.frames / self.fps if self.frames > 0 else 0.0

    def read(self):
        return self.cap.read()

    def seek(self, seconds: float) -> None:
        self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds) * 1000.0)

    def seek_rel(self, delta: float) -> None:
        pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not np.isfinite(pos):
            pos = 0.0
        self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, pos + delta) * 1000.0)

    def seek_frames(self, delta: int) -> None:
        idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0) + delta
        if self.frames > 0:
            idx = max(0, min(self.frames - 1, idx))
        else:
            idx = max(0, idx)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))

    def release(self) -> None:
        self.cap.release()


class CameraSource:
    can_loop = False
    live = True

    def __init__(self, index: int = 0) -> None:
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"не удалось открыть камеру #{index}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if 1.0 <= fps <= 120.0 else 30.0
        self.frames = 0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.duration = 0.0

    def read(self):
        return self.cap.read()

    def seek(self, seconds: float) -> None:
        pass

    def seek_rel(self, delta: float) -> None:
        pass

    def seek_frames(self, delta: int) -> None:
        pass

    def release(self) -> None:
        self.cap.release()


class DemoSource:
    """Процедурный цветок — чтобы проверить плеер без видеофайла."""

    can_loop = False
    live = True
    fps = 30.0
    frames = 0
    width = 960
    height = 540
    duration = 0.0

    def __init__(self) -> None:
        h, w = self.height, self.width
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self._x = (xx - w / 2) / (h * 0.48)
        self._y = (yy - h / 2) / (h * 0.48)
        self._r = np.hypot(self._x, self._y)
        self._theta = np.arctan2(self._y, self._x)
        self.t = 0.0

    def _frame(self) -> np.ndarray:
        t = self.t
        theta, r = self._theta, self._r
        rad = (
            0.74
            + 0.13 * np.cos(5 * theta + t * 1.2)
            + 0.05 * np.cos(9 * theta - t * 2.0)
        )
        dist = np.abs(r - rad)
        petal = np.exp(-((dist * 10.0) ** 2))
        swirl = 0.5 + 0.5 * np.cos(9 * theta + 14 * r - t * 2.5)
        inside = np.clip(1.0 - r / np.maximum(rad, 1e-6), 0.0, 1.0)
        texture = inside * (0.3 + 0.7 * swirl)
        glow = np.clip(petal + texture * 0.6 + 0.03, 0.0, 1.0)

        hue = 0.5 + 0.5 * np.sin(theta + t * 0.4)
        cr = 0.55 + 0.45 * np.sin(2 * np.pi * hue)
        cg = 0.25 + 0.35 * np.sin(2 * np.pi * (hue + 0.33))
        cb = 0.55 + 0.45 * np.cos(2 * np.pi * hue)
        b = (glow * cb + 0.03 * inside) * 255.0
        g = glow * cg * 255.0
        rch = glow * cr * 255.0
        frame = np.dstack([b, g, rch]).clip(0, 255).astype(np.uint8)
        self.t += 1.0 / self.fps
        return frame

    def read(self):
        return True, self._frame()

    def seek(self, seconds: float) -> None:
        self.t = max(0.0, seconds)

    def seek_rel(self, delta: float) -> None:
        self.t = max(0.0, self.t + delta)

    def seek_frames(self, delta: int) -> None:
        self.t = max(0.0, self.t + delta / self.fps)

    def release(self) -> None:
        pass


def fit_grid(
    term_size: tuple[int, int],
    width: int,
    height: int,
    max_width: int = 0,
    cell_aspect: float = 0.5,
) -> tuple[int, int]:
    """Подбирает сетку так, чтобы пропорции кадра сохранялись с учётом знакомест."""
    term_cols, term_rows = term_size
    avail_cols = max(16, term_cols - 1)
    avail_rows = max(6, term_rows - 1)
    if max_width > 0:
        avail_cols = min(avail_cols, max(16, max_width))

    cols = avail_cols
    rows = round(cols * (height / max(width, 1)) * cell_aspect)
    if rows > avail_rows:
        rows = avail_rows
        cols = round(rows * (width / max(height, 1)) / max(cell_aspect, 0.05))
    cols = max(8, min(cols, avail_cols))
    rows = max(4, min(rows, avail_rows))
    return cols, rows


def centered_origin(
    term_size: tuple[int, int], cols: int, rows: int
) -> tuple[int, int]:
    term_cols, term_rows = term_size
    return (max(0, (term_cols - cols) // 2), max(0, (term_rows - rows) // 2))


def title_text(settings: Settings, paused: bool) -> str:
    state = "||" if paused else ">"
    color = "цвет" if settings.color else "моно"
    style = "ярк." if settings.neon else "натур."
    return (
        f"ascii_player {state} | {settings.mode} | {color} | {style} | "
        f"контуры {settings.edges:g} | свеч. {settings.glow:g} | "
        f"насыщ. {settings.saturation:.1f} | {settings.speed:.2f}x"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ascii_player.py",
        description="Видео -> живой цветной ASCII-арт в терминале.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "клавиши:\n"
            "  q/Esc выход        Space пауза\n"
            "  <- -> перемотка    b блоки/ASCII\n"
            "  c цвет             e контуры\n"
            "  t фон              g свечение\n"
            "  +/- насыщенность   [ ] скорость\n"
            "  n ярче             r сначала\n\n"
            "примеры:\n"
            "  python ascii_player.py flowers.mp4\n"
            "  python ascii_player.py flowers.mp4 --mode blocks --width 140\n"
            "  python ascii_player.py neon.mp4 --glow 2\n"
            "  python ascii_player.py --camera\n"
            "  python ascii_player.py --demo\n"
        ),
    )
    parser.add_argument("video", nargs="?", help="путь к видеофайлу")
    parser.add_argument("--camera", action="store_true", help="брать кадры с камеры")
    parser.add_argument("--camera-index", type=int, default=0, help="номер камеры (0)")
    parser.add_argument(
        "--demo", action="store_true", help="встроенная анимация без файла"
    )
    parser.add_argument(
        "--mode",
        choices=["ascii", "blocks"],
        default="ascii",
        help="ascii — символы, blocks — полублоки ▀",
    )
    parser.add_argument(
        "--width", type=int, default=0, help="ширина в символах (0 — во всю консоль)"
    )
    parser.add_argument(
        "--aspect",
        type=float,
        default=0.5,
        help="высота знакоместа / ширина (0.5 по умолчанию)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="частота воспроизведения (0 — как в видео)",
    )
    parser.add_argument("--no-color", action="store_true", help="чёрно-белый режим")
    parser.add_argument(
        "--edges", type=float, default=1.0, help="сила контуров: 0, 1 или 2"
    )
    parser.add_argument(
        "--glow",
        type=float,
        default=1.0,
        help="свечение ярких участков: 0 — выкл, 1 — мягкое, 2 — сильное",
    )
    parser.add_argument(
        "--no-neon",
        dest="neon",
        action="store_false",
        help="натуральное свечение вместо ярких оттенков",
    )
    parser.add_argument(
        "--saturation",
        type=float,
        default=1.35,
        help="насыщенность цвета (1.0 — как в видео)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.8,
        help="гамма-коррекция (0.8 — светлее, 1.0 — без изменений)",
    )
    parser.add_argument(
        "--bg-tint",
        type=float,
        default=0.0,
        help="подсветка фона в ASCII-режиме (0..1)",
    )
    parser.add_argument(
        "--ramp", default=RAMP_DEFAULT, help="строка символов от тёмного к светлому"
    )
    parser.add_argument(
        "--no-loop", dest="loop", action="store_false", help="не повторять видео"
    )
    parser.set_defaults(loop=True)
    parser.add_argument("--start", type=float, default=0.0, help="начать с N секунд")
    parser.add_argument(
        "--speed", type=float, default=1.0, help="скорость воспроизведения"
    )
    return parser


def open_source(args: argparse.Namespace):
    if args.demo and (args.video or args.camera):
        raise SystemExit("--demo нельзя сочетать с видеофайлом или --camera")
    if args.demo:
        return DemoSource()
    if args.camera:
        if args.video:
            raise SystemExit("укажите что-то одно: видеофайл или --camera")
        return CameraSource(args.camera_index)
    if not args.video:
        raise SystemExit(
            "укажите видеофайл, например:\n"
            "  python ascii_player.py flowers.mp4\n"
            "или запустите демо:\n"
            "  python ascii_player.py --demo"
        )
    return VideoSource(args.video)


def _force_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(args.ramp) < 2:
        parser.error("--ramp должен содержать хотя бы 2 символа")

    try:
        src = open_source(args)
    except RuntimeError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2

    settings = Settings(
        mode=args.mode,
        color=not args.no_color,
        saturation=max(0.0, args.saturation),
        edges=max(0.0, args.edges),
        glow=max(0.0, min(3.0, args.glow)),
        neon=args.neon,
        bg_tint=max(0.0, min(1.0, args.bg_tint)),
        gamma=max(0.2, min(3.0, args.gamma)),
        ramp=args.ramp,
        speed=max(0.05, args.speed),
        loop=args.loop,
    )
    if len(settings.ramp) < 2:
        parser.error("--ramp должен содержать хотя бы 2 символа")

    if args.start > 0:
        src.seek(args.start)

    ok, frame = src.read()
    if not ok or frame is None:
        print("Ошибка: не удалось прочитать первый кадр.", file=sys.stderr)
        src.release()
        return 2

    fps = args.fps if args.fps > 0 else src.fps
    fps = max(1.0, min(fps, 240.0))

    def step_time() -> float:
        return 1.0 / (fps * max(settings.speed, 0.05))

    try:
        with Terminal() as term:
            term.title(title_text(settings, False))
            size = term.size()
            cols, rows = fit_grid(
                size, frame.shape[1], frame.shape[0], args.width, args.aspect
            )
            renderer = Renderer(cols, rows, settings, centered_origin(size, cols, rows))
            renderer.draw(renderer.convert(frame))
            last_frame = frame
            paused = False
            redraw = False
            next_t = time.perf_counter() + step_time()
            last_size_check = time.perf_counter()
            quit_now = False

            while not quit_now:
                for raw_key in term.read_keys():
                    key = RU_KEYS.get(raw_key, raw_key)
                    if key in ("q", "esc"):
                        quit_now = True
                        break
                    if key == " ":
                        paused = not paused
                        next_t = time.perf_counter() + step_time()
                    elif key == "b":
                        settings.mode = (
                            "blocks" if settings.mode == "ascii" else "ascii"
                        )
                        redraw = True
                    elif key == "c":
                        settings.color = not settings.color
                        redraw = True
                    elif key == "e":
                        settings.edges = {0.0: 1.0, 1.0: 2.0, 2.0: 0.0}.get(
                            float(settings.edges), 1.0
                        )
                        redraw = True
                    elif key == "t":
                        settings.bg_tint = {0.0: 0.25, 0.25: 0.5, 0.5: 0.0}.get(
                            float(settings.bg_tint), 0.25
                        )
                        redraw = True
                    elif key == "g":
                        if settings.glow <= 0.0:
                            settings.glow = 1.0
                        elif settings.glow < 1.5:
                            settings.glow = 2.0
                        else:
                            settings.glow = 0.0
                        redraw = True
                    elif key == "n":
                        settings.neon = not settings.neon
                        redraw = True
                    elif key in ("+", "="):
                        settings.saturation = min(3.0, settings.saturation + 0.2)
                        redraw = True
                    elif key == "-":
                        settings.saturation = max(0.0, settings.saturation - 0.2)
                        redraw = True
                    elif key == "[":
                        settings.speed = max(0.25, settings.speed - 0.25)
                        next_t = time.perf_counter() + step_time()
                    elif key == "]":
                        settings.speed = min(4.0, settings.speed + 0.25)
                        next_t = time.perf_counter() + step_time()
                    elif key in ("left", "right"):
                        direction = -1 if key == "left" else 1
                        if paused:
                            src.seek_frames(direction)
                            ok2, frame2 = src.read()
                            if ok2 and frame2 is not None:
                                last_frame = frame2
                                renderer.draw(renderer.convert(frame2))
                        else:
                            src.seek_rel(direction * 5.0)
                            next_t = time.perf_counter()
                    elif key == "r":
                        src.seek(0)
                        paused = False
                        redraw = True

                    term.title(title_text(settings, paused))

                if quit_now:
                    break

                # Перерисовка после смены настроек (без чтения нового кадра).
                if redraw:
                    renderer.invalidate()
                    renderer.draw(renderer.convert(last_frame))
                    redraw = False

                # Подхватываем изменение размера окна.
                now = time.perf_counter()
                if now - last_size_check > 0.4:
                    last_size_check = now
                    size = term.size()
                    new_cols, new_rows = fit_grid(
                        size,
                        last_frame.shape[1],
                        last_frame.shape[0],
                        args.width,
                        args.aspect,
                    )
                    if (new_cols, new_rows) != (renderer.cols, renderer.rows):
                        term.clear()
                        renderer = Renderer(
                            new_cols,
                            new_rows,
                            settings,
                            centered_origin(size, new_cols, new_rows),
                        )
                        renderer.draw(renderer.convert(last_frame))

                if paused:
                    time.sleep(0.02)
                    continue

                now = time.perf_counter()
                if now < next_t:
                    time.sleep(min(0.02, next_t - now))
                    continue

                ok, frame = src.read()
                if not ok or frame is None:
                    if settings.loop and src.can_loop:
                        src.seek(0)
                        next_t = time.perf_counter() + step_time()
                        continue
                    break

                last_frame = frame
                renderer.draw(renderer.convert(frame))
                next_t += step_time()
                if next_t < now - step_time():
                    next_t = now + step_time()
    except KeyboardInterrupt:
        pass
    finally:
        src.release()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
