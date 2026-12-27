"""research_theme.py — 科研出版级图表核心库（无第三方 UI 依赖）

提供：期刊图幅与字号规范、出版级 rcParams 主题、色盲友好配色、
        面板字母标注、显著性括号、误差带、多格式导出、图件体检（DIP/QIP）。

示例
----
    import research_theme as rt

    rt.set_style('nature', lang='en')
    fig, ax = rt.make_figure('single', journal='nature', height_mm=60)
    ax.plot(x, y, label='Control')
    ax.set_xlabel('Time (h)')
    ax.set_ylabel('Intensity (a.u.)')
    ax.legend()
    rt.panel_labels(ax, 'a')
    rt.save(fig, 'figures/figure1', formats=('png', 'pdf'))
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

MM_PER_INCH = 25.4

# ---------------------------------------------------------------- 期刊规范
@dataclass(frozen=True)
class Journal:
    """期刊图件基础规范（宽度单位 mm，字号单位 pt）。"""

    key: str
    name: str
    single_mm: float
    double_mm: float
    max_height_mm: float
    body_pt: float
    min_pt: float
    line_pt: float
    font_family: str  # sans | serif | cn
    min_dpi: int
    style_file: str
    notes: str = ""

    @property
    def style_path(self) -> str:
        return str(Path(__file__).resolve().parent.parent / "styles" / self.style_file)


JOURNALS: dict[str, Journal] = {
    "nature": Journal(
        "nature", "Nature / Nature 子刊", 89, 183, 247, 7, 5, 0.75, "sans", 300,
        "research-nature.mplstyle",
        "单栏 89 mm、双栏 183 mm、最大高 247 mm；正文 7 pt（5–7 pt 可接受）；优先矢量 PDF/EPS，位图 ≥300 dpi。",
    ),
    "science": Journal(
        "science", "Science", 55, 183, 247, 6, 5, 0.5, "sans", 600,
        "research-science.mplstyle",
        "单栏 55 mm、双栏 183 mm；字号 6 pt，最小 5 pt；线宽 0.5 pt；位图 600 dpi。",
    ),
    "cell": Journal(
        "cell", "Cell / Cell Press", 85, 174, 234, 7, 5, 0.75, "sans", 300,
        "research-cell.mplstyle",
        "单栏 85 mm、双栏 174 mm、最大高 234 mm；Arial 7 pt；图形摘要宽度 174 mm。",
    ),
    "ieee": Journal(
        "ieee", "IEEE Transactions", 88.9, 181, 235, 8, 8, 0.75, "serif", 300,
        "research-ieee.mplstyle",
        "单栏 3.5 in（88.9 mm）、双栏 7.16 in（181 mm）；Times 8 pt；灰度/线条图 600 dpi。",
    ),
    "elsevier": Journal(
        "elsevier", "Elsevier (通用)", 90, 190, 240, 8, 6, 1.0, "sans", 300,
        "research-cell.mplstyle",
        "单栏 90 mm、双栏 190 mm；字号 8 pt、最小 6 pt；线条图建议 500–1000 dpi。",
    ),
    "acs": Journal(
        "acs", "ACS (American Chemical Society)", 82.5, 178, 233, 8, 4.5, 0.75, "sans", 300,
        "research-nature.mplstyle",
        "单栏 3.25 in（82.5 mm）、双栏 7 in（178 mm）；字号 8 pt（4.5–8 pt）；TIFF/PDF。",
    ),
    "springer": Journal(
        "springer", "Springer", 84, 174, 234, 8, 6, 0.75, "sans", 300,
        "research-cell.mplstyle",
        "单栏 84 mm、双栏 174 mm；字号 8 pt；位图 300 dpi、线条 600 dpi。",
    ),
    "cn-journal": Journal(
        "cn-journal", "中文核心期刊 / 高校学报", 80, 170, 240, 7.5, 7, 0.75, "cn", 600,
        "research-cn-journal.mplstyle",
        "单栏 80 mm、双栏 170 mm；中文字号 7.5 pt（不小于 7 pt，即六号）；中文宋体/黑体 + 数字 Times；位图 600 dpi。",
    ),
    "thesis": Journal(
        "thesis", "学位论文 / 技术报告", 150, 150, 220, 10.5, 8, 0.75, "cn", 300,
        "research-cn-journal.mplstyle",
        "版心宽 150 mm；正文 10.5 pt（五号）；单图通栏排版。",
    ),
    "poster": Journal(
        "poster", "学术海报（A0 竖版）", 800, 800, 1100, 24, 18, 2.0, "sans", 150,
        "research-nature.mplstyle",
        "A0 841×1189 mm，图幅按栏宽 800 mm；字号 ≥18 pt（1.5 m 外可读）；位图 ≥150 dpi。",
    ),
}

JOURNAL_ALIASES = {
    "nature": "nature", "n": "nature", "自然": "nature",
    "science": "science", "科学": "science",
    "cell": "cell", "细胞": "cell", "cellpress": "cell",
    "ieee": "ieee", "trans": "ieee", "电气": "ieee",
    "elsevier": "elsevier", "爱思唯尔": "elsevier", "sd": "elsevier",
    "acs": "acs", "化学": "acs",
    "springer": "springer", "施普林格": "springer",
    "cn": "cn-journal", "cn-journal": "cn-journal", "中文": "cn-journal", "学报": "cn-journal",
    "thesis": "thesis", "论文": "thesis", "report": "thesis", "报告": "thesis",
    "poster": "poster", "海报": "poster",
}

FONT_STACKS = {
    "sans": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "cn": ["Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
           "SimHei", "Arial", "Liberation Sans", "DejaVu Sans"],
}

# ---------------------------------------------------------------- 配色方案
PALETTES: dict[str, list[str]] = {
    # Okabe & Ito (2008)：8 色，对三类色觉障碍均可区分，期刊首选
    "okabe-ito": ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
                  "#E69F00", "#56B4E9", "#000000", "#999999"],
    # Paul Tol bright / muted：高对比、适合线图
    "tol-bright": ["#4477AA", "#EE6677", "#228833", "#CCBB44",
                   "#66CCEE", "#AA3377", "#BBBBBB"],
    "tol-muted": ["#CC6677", "#332288", "#DDCC77", "#117733",
                  "#88CCEE", "#882255", "#44AA99", "#999933",
                  "#AA4499", "#DDDDDD"],
    # npg（Nature 出版集团风格，偏灰调）
    "npg": ["#4C72B0", "#DD8452", "#55A868", "#C44E52",
            "#8172B3", "#937860", "#DA8BC3", "#8C8C8C",
            "#CCB974", "#64B5CD"],
    # lanl（Los Alamos）10 色
    "lanl": ["#000000", "#FFB300", "#803E75", "#FF6800",
             "#A6BDD7", "#C10020", "#CEA262", "#817066",
             "#007D34", "#00538A"],
    "semantic": ["#D55E00", "#0072B2", "#009E73", "#999999"],  # up/down/稳定/无关
    "grayscale": ["#000000", "#333333", "#555555", "#777777",
                  "#999999", "#BBBBBB", "#DDDDDD"],
    "diverging": ["#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7",
                  "#FDDBC7", "#EF8A62", "#B2182B"],
}

RECOMMENDED_CMAPS = {
    "sequential": "cividis",     # 色盲友好、可灰度阅读
    "sequential_alt": "viridis",
    "diverging": "rviz_div",     # 本库自建，蓝—白—橙
    "qualitative": "okabe-ito",
    "cyclical": "twilight_shifted",
    "avoid": ["jet", "rainbow", "hsv", "gist_rainbow"],
}


def get_journal(key: str | Journal = "nature") -> Journal:
    """按名称/别名取期刊规范；None 表示沿用当前主题。"""
    if key is None:
        return _CURRENT_JOURNAL[0]
    if isinstance(key, Journal):
        return key
    k = str(key).strip().lower()
    k = JOURNAL_ALIASES.get(k, k)
    if k not in JOURNALS:
        raise KeyError(f"未知期刊 '{key}'，可选：{', '.join(JOURNALS)}")
    return JOURNALS[k]


def mm(value: float) -> float:
    """毫米转英寸。"""
    return float(value) / MM_PER_INCH


def pt(value_in):  # noqa: D401
    """英寸转毫米。"""
    return float(value_in) * MM_PER_INCH


# ---------------------------------------------------------------- 主题
# 记录最近一次生效的主题，使 save()/caption() 无需重复传期刊参数
_CURRENT_JOURNAL: list[Journal] = [JOURNALS["nature"]]
_CURRENT_LANG: list[str] = ["en"]


def current_journal() -> Journal:
    return _CURRENT_JOURNAL[0]


def available_fonts() -> list[str]:
    """精确列出 matplotlib 字体库中真实存在的族名（不做 fontconfig 别名回退）。"""
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ("Arial", "Helvetica", "Times New Roman", "Liberation Sans",
                  "Liberation Serif", "Noto Sans CJK SC", "Source Han Sans SC",
                  "SimHei", "Microsoft YaHei", "DejaVu Sans")
    return [fam for fam in candidates if fam in names]


def set_style(journal: str | Journal = "nature", lang: str = "en",
              font_scale: float = 1.0, palette: str = "okabe-ito",
              font_size: float | None = None) -> Journal:
    """加载期刊样式。lang='cn' 时启用中文字体栈并关闭 unicode 负号替换。"""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    j = get_journal(journal)
    style = Path(j.style_path)
    if style.exists():
        plt.style.use(str(style))
    else:  # 兜底：样式文件丢失时不静默失败
        plt.style.use("default")

    # 字号以期刊正文基准重新对齐：样式文件默认 7 pt 体系在大幅面载体（学位论文、海报）下会低于下限
    tick_pt = max(j.min_pt, j.body_pt - 0.5)
    mpl.rcParams.update({
        "font.size": j.body_pt,
        "axes.labelsize": j.body_pt,
        "axes.titlesize": j.body_pt,
        "xtick.labelsize": tick_pt,
        "ytick.labelsize": tick_pt,
        "legend.fontsize": tick_pt,
    })

    if font_size is not None:
        mpl.rcParams["font.size"] = font_size
    if font_scale != 1.0:
        for k in ("font.size", "axes.labelsize", "axes.titlesize",
                  "xtick.labelsize", "ytick.labelsize", "legend.fontsize"):
            mpl.rcParams[k] = mpl.rcParams[k] * font_scale

    family = "cn" if lang.lower() in ("cn", "zh", "chinese") else j.font_family
    stack = FONT_STACKS[family]
    if family == "cn":
        mpl.rcParams["font.family"] = ["sans-serif"]
        mpl.rcParams["font.sans-serif"] = stack
        mpl.rcParams["axes.unicode_minus"] = False
    else:
        mpl.rcParams["font.family"] = ["sans-serif"] if family == "sans" else ["serif"]
        mpl.rcParams["font.sans-serif" if family == "sans" else "font.serif"] = stack

    colors = PALETTES.get(palette, PALETTES["okabe-ito"])
    from cycler import cycler
    mpl.rcParams["axes.prop_cycle"] = cycler("color", colors)
    # 保证画布尺寸严格等于设定栏宽（tight 会改变物理尺寸，投稿时不允许）
    mpl.rcParams["savefig.bbox"] = None
    mpl.rcParams["savefig.pad_inches"] = 0
    _CURRENT_JOURNAL[0] = j
    _CURRENT_LANG[0] = "cn" if family == "cn" else "en"
    return j


def make_figure(span: str | float = "single", journal: str | Journal | None = None,
                height_mm: float | None = None, height_ratio: float = 0.72,
                nrows: int = 1, ncols: int = 1, width_scale: float = 1.0,
                sharex: bool = False, sharey: bool = False,
                gridspec_kw: dict | None = None, squeeze: bool = True,
                hspace: float | None = None, wspace: float | None = None,
                **subplots_kw):
    """按期刊栏宽建图。

    span: 'single' | 'double' | '1.5' | 数值(mm)
    height_mm: 缺省时 = 宽度 × height_ratio（单栏常用 0.7–0.8，多栏 0.35–0.5）
    hspace/wspace: 多面板间距（0–1，相对轴高/宽；缺省由 constrained layout 决定）
    """
    import matplotlib.pyplot as plt

    j = current_journal() if journal is None else get_journal(journal)
    if isinstance(span, (int, float)):
        width_mm = float(span)
    elif str(span).lower() in ("double", "2", "full", "通栏", "双栏"):
        width_mm = j.double_mm
    elif str(span).lower() in ("1.5", "onehalf"):
        width_mm = (j.single_mm + j.double_mm) / 2
    else:
        width_mm = j.single_mm
    width_mm *= width_scale

    if height_mm is None:
        height_mm = width_mm * height_ratio
    if ncols > 1 or nrows > 1:
        # 间距交给 constrained layout：不要预设 gridspec 的 hspace/wspace，否则两者叠加导致空白过大
        gridspec_kw = dict(gridspec_kw or {})

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(mm(width_mm), mm(height_mm)),
        sharex=sharex, sharey=sharey,
        gridspec_kw=gridspec_kw, squeeze=squeeze,
        layout="constrained", **subplots_kw,
    )
    if hspace is not None or wspace is not None:
        kw = {}
        if hspace is not None:
            kw["hspace"] = hspace
        if wspace is not None:
            kw["wspace"] = wspace
        fig.set_layout_engine("constrained", **kw)
    return fig, axes


# ---------------------------------------------------------------- 标注
def panel_labels(ax, labels: str | Sequence[str] = None, x: float = -0.14,
                 y: float = 1.04, style: str = "nature", fontsize: float | None = None,
                 color: str = "black"):
    """在单个/多个子图左上角标注面板字母（a、b、c…）。"""
    import matplotlib as mpl

    if labels is None:
        labels = "abcdefghijklmnopqrstuvwxyz"
    if isinstance(ax, np.ndarray):
        axes = ax.ravel()
        if isinstance(labels, str):
            labels = list(labels)
        for a, lab in zip(axes, labels):
            _one_panel(a, lab, x, y, style, fontsize, color)
    else:
        lab = labels if isinstance(labels, str) else labels[0]
        _one_panel(ax, lab, x, y, style, fontsize, color)


def _one_panel(a, lab, x, y, style, fontsize, color):
    import matplotlib as mpl

    fs = fontsize or mpl.rcParams["axes.labelsize"] + 1
    weight = "bold" if style in ("nature", "science", "cell", "cn") else "normal"
    a.text(x, y, str(lab), transform=a.transAxes, fontsize=fs, fontweight=weight,
           va="top", ha="left", color=color, clip_on=False)


def sig_bracket(ax, x1: float, x2: float, y: float, text: str = "*",
                h: float = 0.02, lw: float | None = None,
                fontsize: float | None = None, color: str = "black", pad: float = 0.008):
    """显著性括号。x 为数据坐标，y/h 为轴比例（0–1）。"""
    import matplotlib as mpl

    lw = lw or mpl.rcParams["axes.linewidth"]
    fs = fontsize or mpl.rcParams["axes.labelsize"]
    t = ax.get_xaxis_transform()
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=lw, color=color,
            transform=t, clip_on=False, solid_capstyle="butt")
    ax.text((x1 + x2) / 2, y + h + pad, text, ha="center", va="bottom",
            transform=t, fontsize=fs, color=color, clip_on=False)


def err_band(ax, x, y, lo, hi, color=None, alpha: float = 0.22,
             label: str | None = None, lw: float = 0.0, zorder: int = 1):
    """均值 ± 误差带（不绘制边框，避免与线条产生伪影）。"""
    (line,) = ax.plot(x, y, color=color, label=label, zorder=zorder + 1)
    ax.fill_between(x, lo, hi, color=line.get_color(), alpha=alpha, lw=lw, zorder=zorder)
    return line


def describe_figure(ax) -> str:
    """返回当前图幅信息，便于写入日志。"""
    fig = ax.figure
    w, h = fig.get_size_inches()
    return f"{w * MM_PER_INCH:.1f} × {h * MM_PER_INCH:.1f} mm"


# ---------------------------------------------------------------- 色觉
_CVD = {
    # Machado et al. (2009) 简化矩阵，作用于线性 RGB
    "protanopia": [[0.152286, 1.052583, -0.204868],
                   [0.114503, 0.786281, 0.099216],
                   [-0.003882, -0.048116, 1.051998]],
    "deuteranopia": [[0.367322, 0.860646, -0.227968],
                     [0.280085, 0.672501, 0.047413],
                     [-0.011820, 0.042940, 0.968881]],
    "tritanopia": [[1.255528, -0.076749, -0.178779],
                   [-0.078411, 0.930809, 0.147602],
                   [0.004733, 0.691367, 0.303900]],
}


def simulate_cvd(image, kind: str = "deuteranopia"):
    """对 RGB 数组或图片路径做色觉障碍模拟，返回 uint8 RGB 数组。"""
    arr = _to_rgb_array(image)
    m = np.array(_CVD[kind], dtype=float)
    out = arr.reshape(-1, 3) @ m.T
    return np.clip(out, 0, 255).reshape(arr.shape).astype(np.uint8)


def _to_rgb_array(image):
    if isinstance(image, np.ndarray):
        a = image
        if a.ndim == 2:
            a = np.stack([a] * 3, axis=-1)
        return a[..., :3].astype(float)
    from PIL import Image
    return np.asarray(Image.open(image).convert("RGB")).astype(float)


def luminance(colors: Sequence[str]) -> list[float]:
    """WCAG 相对亮度（0–1），用于灰度可辨性检查。"""
    vals = []
    for c in colors:
        rgb = np.array(_hex_to_rgb(c)) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        vals.append(float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]))
    return vals


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def palette_colors(name: str = "okabe-ito", n: int | None = None) -> list[str]:
    base = PALETTES.get(name)
    if base is None:
        raise KeyError(f"未知配色 '{name}'，可选：{', '.join(PALETTES)}")
    if n is None or n <= len(base):
        return base[: n or len(base)]
    out = list(base)
    for i in range(n - len(base)):  # 超出时循环并做亮度微调
        c = base[i % len(base)]
        rgb = np.array(_hex_to_rgb(c)) / 255.0
        factor = 0.75 if (i // len(base)) % 2 else 1.25
        mod = tuple(int(v * 255) for v in np.clip(rgb * factor, 0, 1))
        out.append("#%02X%02X%02X" % mod)
    return out


def diverging_cmap(name: str = "rviz_div"):
    """蓝—白—橙双向色标（色盲安全，替代 jet/RdBu 的默认选择）。"""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        name, ["#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#EF8A62", "#B2182B"]
    )


# ---------------------------------------------------------------- 导出
def save(fig, stem: str | Path, formats: Iterable[str] = ("png", "pdf"),
         dpi: int | None = None, journal: str | Journal | None = None,
         outdir: str | Path | None = None, metadata: dict | None = None,
         tight: bool = False, pad_inches: float = 0.02,
         flatten: bool = True) -> list[Path]:
    """保存图表：PDF/SVG 保矢量，PNG/TIFF 按期刊 dpi，TIFF 用 LZW 无损压缩。

    journal 省略时沿用 set_style 最近一次设定的期刊（避免 dpi 与规范脱节）。
    默认保持画布尺寸严格等于 make_figure 给定的栏宽（投稿要求精确宽度）。
    需要裁掉多余留白时传 tight=True（会轻微改变物理尺寸）。
    flatten=True 时把 PNG/TIFF 的 alpha 通道压到白底并转为 RGB——期刊普遍不接受透明通道。
    """
    j = get_journal(journal) if journal is not None else _CURRENT_JOURNAL[-1]
    dpi = dpi or j.min_dpi
    stem = Path(stem)
    if outdir is not None:
        stem = Path(outdir) / stem.name
    stem.parent.mkdir(parents=True, exist_ok=True)

    meta = {"Creator": "research-viz", "Producer": "matplotlib"}
    meta.update(metadata or {})

    written: list[Path] = []
    for fmt in formats:
        f = fmt.lower().lstrip(".")
        f = {"tif": "tiff"}.get(f, f)
        path = stem.with_suffix("." + f)
        kwargs = dict(dpi=dpi, bbox_inches="tight" if tight else None,
                      pad_inches=pad_inches, facecolor="white")
        # metadata 仅矢量后端支持，且各后端允许的键不同：SVG 不接受 Producer
        if f in ("pdf", "eps", "ps"):
            kwargs["metadata"] = meta
        elif f == "svg":
            kwargs["metadata"] = {"Creator": meta.get("Creator", "research-viz")}
        if f == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        if f in ("png", "jpg", "jpeg"):
            kwargs["pil_kwargs"] = {"optimize": True}
        if f == "svg":
            kwargs.pop("dpi", None)
        fig.savefig(path, format=f, **kwargs)
        if flatten and f in ("png", "tiff"):
            _flatten_alpha(path, dpi)
        written.append(path)
    return written


def _flatten_alpha(path: Path, dpi: int) -> None:
    """把带 alpha 的位图压到白底并保存为 RGB，保留 dpi 元数据。"""
    from PIL import Image

    with Image.open(path) as im:
        if im.mode not in ("RGBA", "LA", "PA", "P"):
            return
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        kw = {"dpi": (dpi, dpi)}
        if path.suffix.lower() in (".tif", ".tiff"):
            kw["compression"] = "tiff_lzw"
        else:
            kw["optimize"] = True
        bg.save(path, **kw)


# ---------------------------------------------------------------- 体检
_CHECK_IDS = ("format", "size", "resolution", "fontsize", "color", "vector")


def _status(cond_bool: bool, warn: bool = False) -> str:
    return "pass" if cond_bool else ("warn" if warn else "fail")


def _probe_raster(path: Path) -> dict:
    from PIL import Image

    with Image.open(path) as im:
        info = im.info
        dpi = info.get("dpi")
        d = {"pixels": im.size, "mode": im.mode, "dpi": None,
             "bits": 8 * len(im.getbands()), "compression": info.get("compression")}
        if dpi:
            d["dpi"] = round(float(dpi[0]), 1)
            d["size_mm"] = (round(im.size[0] / dpi[0] * MM_PER_INCH, 1),
                            round(im.size[1] / dpi[1] * MM_PER_INCH, 1))
        else:
            # 无 DPI 标签时按 72 假定尺寸，仅作参考
            d["size_mm"] = (round(im.size[0] / 72 * MM_PER_INCH, 1),
                            round(im.size[1] / 72 * MM_PER_INCH, 1))
        return d


def _probe_pdf(path: Path) -> dict:
    import fitz

    d = {"pages": 0, "fonts": [], "embedded": True, "min_font_pt": None,
         "images": 0, "layers": 0}
    with fitz.open(path) as doc:
        d["pages"] = doc.page_count
        page = doc[0]
        w_mm = page.rect.width / 72 * MM_PER_INCH
        h_mm = page.rect.height / 72 * MM_PER_INCH
        d["size_mm"] = (round(w_mm, 1), round(h_mm, 1))
        d["dpi"] = None  # 矢量文件不适用
        fonts = page.get_fonts(full=True)
        sizes = []
        for f in fonts:
            xref, ext, ftype, basefont = f[0], f[1], f[2], f[3]
            name = re.sub(r"^[A-Z]{6}\+", "", str(basefont))
            emb = bool(ext and ext.lower() not in ("n/a", "none"))
            d["fonts"].append({"name": name, "type": ftype, "embedded": emb})
            d["embedded"] = d["embedded"] and emb
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("text", "").strip():
                        sizes.append(round(float(span["size"]), 2))
        d["raw_min_font_pt"] = min(sizes) if sizes else None
        # 数学上下标（$log_2$ 的 2）会显著小于正文字号，剔除后再评估"实际可读字号"
        if sizes:
            median = float(np.median(sizes))
            body = [s for s in sizes if s >= median * 0.8] or sizes
            d["min_font_pt"] = min(body)
        else:
            d["min_font_pt"] = None
        d["images"] = len(page.get_images(full=True))
    return d


def check_figure(path: str | Path, journal: str | Journal | None = None,
                 min_dpi: int | None = None, strict: bool = False) -> dict:
    """图件体检：分辨率、物理尺寸、最小字号、字体嵌入、色彩模式。

    返回 dict：file / format / metrics / checks[] / ok / summary
    """
    p = Path(path)
    j = current_journal() if journal is None else get_journal(journal)
    rep = {"file": str(p), "journal": j.key, "format": p.suffix.lower().lstrip("."),
           "metrics": {}, "checks": [], "ok": True, "summary": ""}
    if not p.exists():
        rep["ok"] = False
        rep["checks"].append({"id": "format", "status": "fail", "msg": "文件不存在"})
        rep["summary"] = "文件不存在"
        return rep

    fmt = rep["format"]
    required_dpi = min_dpi or j.min_dpi

    if fmt in ("png", "tif", "tiff", "jpg", "jpeg"):
        m = _probe_raster(p)
        rep["metrics"].update(m)
        vec = False
    elif fmt == "pdf":
        m = _probe_pdf(p)
        rep["metrics"].update(m)
        vec = True
    elif fmt == "svg":
        txt = p.read_text(encoding="utf-8", errors="ignore")
        head = txt[:3000]

        def _svg_dim(tag: str):
            for unit, factor in (("in", MM_PER_INCH), ("pt", MM_PER_INCH / 72),
                                 ("px", MM_PER_INCH / 96)):
                mm_ = re.search(rf'{tag}="([\d.]+){unit}"', head)
                if mm_:
                    return round(float(mm_.group(1)) * factor, 1)
            return None

        size_mm = (_svg_dim("width"), _svg_dim("height"))
        if None in size_mm:
            size_mm = None
        fs = [float(x) for x in re.findall(r"font-size:\s*([\d.]+)px", txt)]
        m = {"size_mm": size_mm, "dpi": None, "fonts": [], "embedded": None,
             "min_font_pt": round(min(fs) * 0.75, 2) if fs else None,  # px→pt 仅供参考
             "text_as_path": "<text" not in txt}
        rep["metrics"].update(m)
        vec = True
    else:
        rep["checks"].append({"id": "format", "status": "fail",
                              "msg": f"不支持的文件类型 .{fmt}；期刊通常接受 PDF/EPS/SVG/TIFF/PNG"})
        rep["ok"] = False
        rep["summary"] = "不支持的格式"
        return rep

    # 1) 分辨率
    if vec:
        rep["checks"].append({"id": "resolution", "status": "pass",
                              "msg": "矢量格式，无分辨率限制（内嵌位图需单独确认）"})
    else:
        dpi = rep["metrics"].get("dpi")
        ok = bool(dpi) and dpi >= required_dpi - 1
        rep["checks"].append({
            "id": "resolution",
            "status": _status(ok, warn=bool(dpi) and dpi >= required_dpi * 0.8),
            "msg": (f"{dpi} dpi ≥ {required_dpi} dpi" if ok else
                    (f"缺少 DPI 标签（按像素 {rep['metrics']['pixels']} 推断不可靠）"
                     if not dpi else f"{dpi} dpi < 要求 {required_dpi} dpi")),
        })

    # 2) 物理尺寸
    size = rep["metrics"].get("size_mm")
    if size:
        w, h = size
        if w > j.double_mm + 1.5:
            s, msg = "fail", f"宽 {w} mm 超过双栏 {j.double_mm} mm，排版会被整体缩小导致字号过小"
        elif w <= j.single_mm + 1.0:
            s, msg = "pass", f"宽 {w} mm 适配单栏 {j.single_mm} mm"
        elif abs(w - j.double_mm) <= 3.0:
            s, msg = "pass", f"宽 {w} mm 适配双栏 {j.double_mm} mm"
        else:
            s, msg = "warn", f"宽 {w} mm 介于单栏 {j.single_mm} / 双栏 {j.double_mm} mm，排版会强制缩放"
        if h > j.max_height_mm:
            s, msg = "fail", f"高 {h} mm 超过最大高 {j.max_height_mm} mm"
        rep["checks"].append({"id": "size", "status": s, "msg": msg})

    # 3) 最小字号
    min_pt = rep["metrics"].get("min_font_pt")
    if min_pt is not None:
        ok = min_pt >= j.min_pt
        if fmt == "svg":  # SVG 以 px 记录字号，实际 pt 随查看器缩放，仅作提示
            rep["checks"].append({
                "id": "fontsize", "status": "warn",
                "msg": f"记录字号 {min_pt} pt（px→pt 估算）；SVG 实际字号随缩放变化，请目视核对 ≥ {j.min_pt} pt",
            })
        else:
            rep["checks"].append({
                "id": "fontsize", "status": _status(ok, warn=min_pt >= j.min_pt * 0.9),
                "msg": f"最小字号 {min_pt} pt（要求 ≥ {j.min_pt} pt）",
            })

    # 4) 色彩模式
    mode = rep["metrics"].get("mode")
    if mode:
        if mode in ("RGBA", "LA", "P"):
            rep["checks"].append({"id": "color", "status": "warn",
                                  "msg": f"色彩模式 {mode}：含透明通道/调色板，期刊通常要求 RGB 或 CMYK 无 alpha"})
        elif mode == "CMYK":
            rep["checks"].append({"id": "color", "status": "pass", "msg": "CMYK（印刷用）"})
        else:
            rep["checks"].append({"id": "color", "status": "pass", "msg": f"色彩模式 {mode}"})

    # 5) 字体嵌入（仅 PDF）
    if fmt == "pdf":
        emb = rep["metrics"].get("embedded")
        fonts = rep["metrics"].get("fonts", [])
        rep["checks"].append({
            "id": "vector", "status": _status(bool(emb)),
            "msg": ("字体已全部嵌入" if emb else
                    f"存在未嵌入字体：{[f['name'] for f in fonts if not f['embedded']]}，投稿前须嵌入或转曲"),
        })
    elif fmt == "svg":
        rep["checks"].append({
            "id": "vector", "status": "pass" if not rep["metrics"].get("text_as_path") else "warn",
            "msg": "文本为可编辑 <text>" if not rep["metrics"].get("text_as_path") else "文本已转为路径（不可编辑，但字体安全）",
        })

    fails = [c for c in rep["checks"] if c["status"] == "fail"]
    warns = [c for c in rep["checks"] if c["status"] == "warn"]
    rep["ok"] = not fails if strict else len(fails) == 0
    rep["summary"] = (f"{len(fails)} 项不通过、{len(warns)} 项警告" if fails or warns
                      else "全部通过")
    return rep


def check_report_markdown(report: dict) -> str:
    """把体检结果渲染为 Markdown 表格，便于直接贴入投稿记录。"""
    lines = [f"### 图件体检：`{Path(report['file']).name}`（{report['journal']}）", ""]
    lines.append("| 检查项 | 结果 | 说明 |")
    lines.append("|---|---|---|")
    icon = {"pass": "通过", "warn": "警告", "fail": "不通过"}
    for c in report["checks"]:
        lines.append(f"| {c['id']} | {icon.get(c['status'], c['status'])} | {c['msg']} |")
    m = report.get("metrics", {})
    if m.get("size_mm"):
        lines += ["", f"- 尺寸：{m['size_mm'][0]} × {m['size_mm'][1]} mm"]
    if m.get("dpi"):
        lines.append(f"- 分辨率：{m['dpi']} dpi")
    if m.get("pixels"):
        lines.append(f"- 像素：{m['pixels'][0]} × {m['pixels'][1]}")
    if m.get("min_font_pt"):
        lines.append(f"- 最小字号：{m['min_font_pt']} pt")
    lines += ["", f"**结论：{report['summary']}**"]
    return "\n".join(lines)


# ---------------------------------------------------------------- 应用入口
def apply_all(journal: str = "nature", lang: str = "en", palette: str = "okabe-ito") -> Journal:
    """一行式初始化（CLI 与 notebook 通用）。"""
    set_style(journal, lang=lang, palette=palette)
    from matplotlib import rcParams
    rcParams["figure.facecolor"] = "white"
    return get_journal(journal)


def journal_table() -> list[dict]:
    """返回全部期刊规范，供文档/表格复用。"""
    return [asdict(j) for j in JOURNALS.values()]


if __name__ == "__main__":
    for j in JOURNALS.values():
        print(f"{j.key:12s} {j.name:32s} 单栏 {j.single_mm:5.1f} mm 双栏 {j.double_mm:6.1f} mm "
              f"{j.body_pt} pt/{j.min_dpi} dpi")
