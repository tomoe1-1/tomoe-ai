"""Identify full-screen art frames that OAS has no page rule for.

Provides two helpers for offline-testable, OCR-based identity:

- ``identify_screen_transition``: returns ``'loading'`` / ``'victory_art'``
  when the current screenshot matches a known full-screen artwork tell.
- ``wait_out_screen_transition``: waits while such art is on screen.

Only legitimate-full-screen-art tell screens may match. The identity check is
deliberately invoked only on **failure paths** (an about-to-be-raised UI
verification, an unrecognized-screen close, or an ESC recovery miss), never in
the per-frame detection hot loop, because OCR is far slower than templates.
"""
from __future__ import annotations

from module.atom.ocr import RuleOcr

LOADING_FOOTER_ROI = (240, 660, 800, 55)
#: Duel victory pose: streak counter bottom-left ('2连胜'), slogan slab right side.
VICTORY_STREAK_ROI = (340, 590, 200, 85)
VICTORY_SLOGAN_ROI = (990, 245, 290, 120)


def _clean(text: str) -> str:
    return ''.join(ch for ch in text if ch.isalnum())


LOADING_TELLS = ('yys163com',)
#: Victory poses that cover the whole screen before the underlying page reappears.
VICTORY_STREAK_TELLS = ('连胜',)
VICTORY_SLOGAN_TELLS = ('一夫当关',)


def _ocr_hits(image, roi: tuple[int, int, int, int], needles: tuple[str, ...]) -> bool:
    """OCR one region and look for cleaned-substring hits."""
    rule = RuleOcr(roi=roi, area=roi, mode='Full', method='Default', keyword='',
                   name=f'screen_transition_{roi[0]}_{roi[1]}')
    rule.score = 0.8
    try:
        results = rule.detect_and_ocr(image)
    except Exception:
        return False
    if not results:
        return False
    wanted = tuple(_clean(needle) for needle in needles)
    for result in results:
        cleaned = _clean(''.join(result.ocr_text.split()))
        if cleaned and any(needle in cleaned for needle in wanted):
            return True
    return False


def identify_screen_transition(task) -> str | None:
    """Return the identity of known full-screen artwork on the current frame."""
    image = getattr(getattr(task, 'device', None), 'image', None)
    if image is None or image.ndim < 2:
        return None
    if _ocr_hits(image, LOADING_FOOTER_ROI, LOADING_TELLS):
        return 'loading'
    if _ocr_hits(image, VICTORY_STREAK_ROI, VICTORY_STREAK_TELLS) \
            and _ocr_hits(image, VICTORY_SLOGAN_ROI, VICTORY_SLOGAN_TELLS):
        return 'victory_art'
    return None


def wait_out_screen_transition(task, deadline_check=None, max_wait: float = 45.0) -> str | None:
    """Wait while a transition artwork covers the screen.

    Args:
        task: OAS task providing ``device.screenshot``/``device.image``.
        deadline_check: optional callable returning False when the caller must
            stop waiting immediately.
        max_wait: hard wait ceiling regardless of identity.

    Returns:
        The last observed identity, or ``None`` once the artwork is gone
        and the helper never saw one.
    """
    from time import monotonic

    device = getattr(task, 'device', None)
    if device is None:
        return None
    end = monotonic() + max_wait
    identity = None
    while monotonic() < end:
        if deadline_check is not None and not deadline_check():
            return identity
        identity = identify_screen_transition(task)
        if identity is None:
            return None
        device.sleep(2.0)
        device.screenshot()
    return identity
