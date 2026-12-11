"""Figure typefaces: SF Pro for text labels and Helvetica Bold for titles, when the machine has them (macOS with
SF Pro installed). Fonts are subset into the system temp directory; no font files are distributed. On any other machine
every function here is a no-op and matplotlib falls back to Helvetica / Arial / DejaVu Sans (blurtwist/style.py), which
changes the look of the figures but not their content.
"""
from pathlib import Path
import tempfile
import hashlib
from matplotlib import font_manager as fm
import logging

logging.getLogger('fontTools').setLevel(logging.ERROR)   # subsetting chatter

SF_PRO = Path('/Library/Fonts/SF-Pro.ttf')
HELVETICA = Path('/System/Library/Fonts/Helvetica.ttc')


def available():
    return SF_PRO.exists() and HELVETICA.exists()


def sf_pro(extra_text='', include_italic=False):
    """FontProperties for 'Regular' (+ 'Italic') SF Pro and 'Semibold'/'Bold' Helvetica Bold; {} when unavailable."""
    source = SF_PRO
    if not available():
        return {}
    try:
        import fontTools  # noqa: F401
    except ImportError:
        return {}
    cache = Path(tempfile.gettempdir()) / 'blurtwist_fonts'; cache.mkdir(exist_ok=True)
    chars = ''.join(chr(i) for i in range(32, 127)) + '·'
    extra = ''.join(sorted(set(extra_text) - set(chars)))
    chars += extra
    tag = 'v2' if not extra else 'v3-' + hashlib.sha256(extra.encode()).hexdigest()[:10]
    result = {}
    styles = [('Regular', 400)] + ([('Italic', 400)] if include_italic else [])
    for suffix, weight in styles:
        font_source = source.with_name('SF-Pro-Italic.ttf') if suffix == 'Italic' else source
        if not font_source.exists():
            raise FileNotFoundError(font_source)
        path = cache / f'SFProFigure-{tag}-{suffix}.ttf'
        if not path.exists():
            from fontTools.ttLib import TTFont
            from fontTools import subset
            from fontTools.varLib.instancer import instantiateVariableFont
            font = TTFont(font_source); sub = subset.Subsetter(); sub.populate(text=chars); sub.subset(font)
            axes = {a.axisTag for a in font['fvar'].axes}
            limits = {k: v for k, v in {'wght': weight, 'wdth': 100, 'opsz': 17}.items() if k in axes}
            font = instantiateVariableFont(font, limits, inplace=True)
            for platform, encoding, language in [(3, 1, 0x409), (1, 0, 0)]:
                for nameid, value in [(1, 'SF Pro Figure'), (2, suffix), (4, 'SF Pro Figure ' + suffix), (6, 'SFProFigure-' + suffix), (16, 'SF Pro Figure'), (17, suffix)]:
                    font['name'].setName(value, nameid, platform, encoding, language)
            font.save(path)
        result[suffix] = fm.FontProperties(fname=str(path))
    # Titles: Helvetica Bold (face 1 of the TTC), registered under the 'Semibold' and 'Bold' keys.
    path = cache / f'HelveticaFigure-v4-{tag}-Bold.ttf'
    if not path.exists():
        from fontTools.ttLib import TTFont
        from fontTools import subset
        font = TTFont(HELVETICA, fontNumber=1)
        sub = subset.Subsetter(); sub.populate(text=chars); sub.subset(font)
        for platform, encoding, language in [(3, 1, 0x409), (1, 0, 0)]:
            for nameid, value in [(1, 'Helvetica'), (2, 'Bold'), (4, 'Helvetica Bold'), (6, 'Helvetica-Bold'), (16, 'Helvetica'), (17, 'Bold')]:
                font['name'].setName(value, nameid, platform, encoding, language)
        font.save(path)
    result['Semibold'] = fm.FontProperties(fname=str(path))
    result['Bold'] = result['Semibold'].copy()
    return result


def apply_diagram_fonts(fig):
    """Apply the same title/label faces to axes, ticks, legends and annotations (no-op without the fonts)."""
    from matplotlib.text import Text
    if not available():
        return
    fig.canvas.draw()
    items = fig.findobj(Text)
    fonts = sf_pro(extra_text=''.join(t.get_text() for t in items), include_italic=True)
    if not fonts:
        return
    for item in items:
        weight = item.get_fontweight(); style = item.get_fontstyle()
        bold = weight in ['bold', 'heavy', 'semibold', 'demibold', 'black'] or isinstance(weight, (int, float)) and weight >= 600
        face = 'Semibold' if bold else 'Italic' if style in ['italic', 'oblique'] else 'Regular'
        prop = fonts[face].copy(); prop.set_size(item.get_fontsize())
        item.set_fontproperties(prop)
