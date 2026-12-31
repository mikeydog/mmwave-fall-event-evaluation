"""Regenerate v12 figures with English annotations from the frozen v11 data.

All plotting functions and numerical inputs are inherited unchanged from
make_v11_figures.py.  This wrapper localizes display strings only at the
rendering boundary, so Chinese dataframe column keys and all evidence values
remain untouched.
"""
from __future__ import annotations

import json
import re

import make_v11_figures as m
from figure_english_labels import FIG_TRANSLATIONS


CJK = re.compile(r"[\u4e00-\u9fff]")
REPLACEMENTS = sorted(FIG_TRANSLATIONS.items(), key=lambda kv: len(kv[0]), reverse=True)


def localize(text: str) -> str:
    text = str(text)
    if not CJK.search(text):
        return text
    if text in FIG_TRANSLATIONS:
        return FIG_TRANSLATIONS[text]
    out = text
    for zh, en in REPLACEMENTS:
        if zh in out:
            out = out.replace(zh, en)
    if CJK.search(out):
        raise RuntimeError(f"Untranslated figure label: {text!r} -> {out!r}")
    return out


_text = m.Plot.text
_wrap = m.Plot.wrap
_width = m.Plot.text_width
_rotated = m.rotated_text
_register = m.register


def text(self, xy, text, *args, **kwargs):
    return _text(self, xy, localize(text), *args, **kwargs)


def wrap(self, text, *args, **kwargs):
    return _wrap(self, localize(text), *args, **kwargs)


def text_width(self, text, *args, **kwargs):
    return _width(self, localize(text), *args, **kwargs)


def rotated_text(p, center, text, *args, **kwargs):
    return _rotated(p, center, localize(text), *args, **kwargs)


def register(path, number, title, source_keys):
    return _register(path, number, localize(title), source_keys)


m.Plot.text = text
m.Plot.wrap = wrap
m.Plot.text_width = text_width
m.rotated_text = rotated_text
m.register = register


def main() -> None:
    m.MANIFEST.clear()
    m.figure1()
    m.figure2()
    m.figure3()
    m.figure4_decision_time_english()
    # In the localized source the missing-frame figure retains the internal
    # function name ``figure4``; it registers output figure number 5.
    m.figure4()
    m.figure5()
    m.figure6()
    m.figure7()
    m.figure9()
    m.figure10()
    manifest_path = m.ROOT / "figures_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "v12-figures-en-2",
                "evidence_ledger": str(m.LEDGER_PATH),
                "language": "en",
                "figures": m.MANIFEST,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
