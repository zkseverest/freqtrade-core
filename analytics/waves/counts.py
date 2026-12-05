"""
Шаблоны ЧАСТИЧНЫХ разметок импульса на последних подтверждённых пивотах (одна степень = один вариант ZigZag).

Состояния (направление вверх; вниз — зеркально через отражение цен):
  w2 — [L0, H1]             : завершена W1, идёт W2  → проекции конца W2 (0.5/0.618/0.786×W1), инвалидация L0
  w3 — [L0, H1, L2]         : завершена W2, идёт W3  → проекции конца W3 (1.0/1.618/2.618×W1 от L2), инвалидация L0
  w4 — [L0, H1, L2, H3]     : завершена W3, идёт W4  → проекции конца W4 (0.236/0.382/0.5×W3 от H3, только выше H1), инвалидация H1
  w5 — [L0, H1, L2, H3, L4] : завершена W4, идёт W5  → проекции конца W5 (0.618/1.0×W1 от L4; 0.618×(H3−L0) от L4), инвалидация L4

Жёсткие правила: (1) L2 > L0; (3) L4 > H1 (W4 не в зоне W1); W3 не самая короткая — при len3 < len1 цель W5 ограничена len3.
Коррекция A-B-C покрывается зеркальными шаблонами (C = «W3 вниз», проекция 1.0×A входит в набор).
"""
from dataclasses import dataclass

W2_RET = (0.5, 0.618, 0.786)
W3_EXT = (1.0, 1.618, 2.618)
W4_RET = (0.236, 0.382, 0.5)
W5_EXT = (0.618, 1.0)


@dataclass
class State:
    """Одна частичная разметка: где мы сейчас и где может закончиться текущая волна."""

    name: str          # w2 / w3 / w4 / w5
    direction: int     # +1 импульс вверх, −1 вниз
    score: float       # вес по гайдлайнам (1.0 — каноничная геометрия)
    proj: list[float]  # уровни возможного завершения ТЕКУЩЕЙ волны
    inval: float       # уровень инвалидации разметки
    anchors: dict      # P0..P4 (цены) для торгового плана


def _up_templates(p: list[float], k: list[int]) -> list[State]:
    """Шаблоны для направления вверх на последних пивотах p (цены) с типами k (+1/−1)."""
    out: list[State] = []
    if len(p) < 2:
        return out
    last = k[-1]
    if last == 1:  # последний пивот — high: конец W1 (→ w2) или конец W3 (→ w4)
        L0, H1 = p[-2], p[-1]
        len1 = H1 - L0
        if len1 > 0:
            out.append(State("w2", 1, 1.0, [H1 - len1 * r for r in W2_RET], L0, {"P0": L0, "P1": H1}))
        if len(p) >= 4:
            L0, H1, L2, H3 = p[-4], p[-3], p[-2], p[-1]
            len1, len3 = H1 - L0, H3 - L2
            r2 = (H1 - L2) / len1 if len1 > 0 else 9.0
            if len1 > 0 and L2 > L0 and 0.2 <= r2 <= 0.99 and H3 > H1:
                score = (1.0 if 0.382 <= r2 <= 0.786 else 0.6) * (1.0 if len3 >= len1 else 0.6)
                proj = [H3 - len3 * r for r in W4_RET]
                proj = [x for x in proj if x > H1]  # правило 3
                if proj:
                    out.append(State("w4", 1, score, proj, H1, {"P0": L0, "P1": H1, "P2": L2, "P3": H3}))
    else:  # последний пивот — low: конец W2 (→ w3) или конец W4 (→ w5)
        if len(p) >= 3:
            L0, H1, L2 = p[-3], p[-2], p[-1]
            len1 = H1 - L0
            r2 = (H1 - L2) / len1 if len1 > 0 else 9.0
            if len1 > 0 and L2 > L0 and 0.2 <= r2 <= 0.99:
                score = 1.0 if 0.382 <= r2 <= 0.786 else 0.6
                out.append(State("w3", 1, score, [L2 + len1 * e for e in W3_EXT], L0, {"P0": L0, "P1": H1, "P2": L2}))
        if len(p) >= 5:
            L0, H1, L2, H3, L4 = p[-5], p[-4], p[-3], p[-2], p[-1]
            len1, len3 = H1 - L0, H3 - L2
            r2 = (H1 - L2) / len1 if len1 > 0 else 9.0
            if len1 > 0 and L2 > L0 and 0.2 <= r2 <= 0.99 and H3 > H1 and H1 < L4 < H3:
                score = (1.0 if 0.382 <= r2 <= 0.786 else 0.6) * (1.0 if len3 >= len1 else 0.6)
                proj = [L4 + len1 * e for e in W5_EXT] + [L4 + 0.618 * (H3 - L0)]
                if len3 < len1:  # W3 не должна оказаться самой короткой
                    proj = [x for x in proj if x <= L4 + len3]
                if proj:
                    out.append(State("w5", 1, score, proj, L4, {"P0": L0, "P1": H1, "P2": L2, "P3": H3, "P4": L4}))
    return out


def states_from_pivots(prices: list[float], kinds: list[int]) -> list[State]:
    """Все допустимые частичные разметки (оба направления) на последних подтверждённых пивотах."""
    up = _up_templates(prices, kinds)
    mirrored = _up_templates([-x for x in prices], [-x for x in kinds])
    down = [
        State(s.name, -1, s.score, [-x for x in s.proj], -s.inval, {key: -v for key, v in s.anchors.items()})
        for s in mirrored
    ]
    return up + down
