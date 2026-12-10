"""Language of the text that the package prints (tables, messages, errors): "en" or "ja".

パッケージが画面に出す文 (表，メッセージ，エラー) の言語．"en" か "ja"．
Set it with ``pybacklaue.defaults.lang = "ja"``.
"""
from __future__ import annotations

_state = {"lang": "en"}


def set_lang(lang: str) -> None:
    if lang not in ("en", "ja"):
        raise ValueError('lang must be "en" or "ja" / lang は "en" か "ja"')
    _state["lang"] = lang


def get_lang() -> str:
    return _state["lang"]


def tr(en: str, ja: str) -> str:
    """Return the English or the Japanese text according to the current language."""
    return ja if _state["lang"] == "ja" else en
