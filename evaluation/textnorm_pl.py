#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One encoding for the same letters of a text (clean), so that two encodings of one letter are not counted as an
error. Imported by metrics.py.

This file holds only what training uses. The rewriting of numerals and units to one written form
("pięćset złotych" -> "500 zł"), which evaluate.py and check_set.py need, is not here.
"""
from __future__ import annotations

import unicodedata


def clean(text: str) -> str:
    """One encoding for the same letters: composed characters, and one of the two "µ" signs."""
    return unicodedata.normalize("NFC", text).replace("μ", "µ")
