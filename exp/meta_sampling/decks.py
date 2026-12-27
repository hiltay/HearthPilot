"""Strict v1 deckstrings and a checked handoff to Experiment validate-decks."""

import base64
import hashlib
import json
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Deck:
    format: int
    hero: int
    main: tuple  # (card, count)
    sides: tuple  # (card, count, owner), in wire order


def decode(code):
    if not isinstance(code, str) or len(code) > 1024 or not code.startswith("AAE"):
        raise ValueError("expected a v1 deckstring")
    data = iter(base64.b64decode(code, validate=True))

    def read():
        value = 0
        for shift in range(0, 35, 7):
            byte = next(data, None)
            if byte is None:
                raise ValueError("truncated deckstring")
            value |= (byte & 127) << shift
            if byte < 128 and value <= 0x7FFFFFFF:
                return value
        raise ValueError("invalid integer")

    def entries(side):
        result = []
        for fixed in (1, 2, None):
            count = read()
            if count > 400:
                raise ValueError("too many entries")
            for _ in range(count):
                # DeckCodeText: the many-copy section reverses card/count on sides.
                if side:
                    qty = fixed or read()
                    row = (read(), qty, read())
                else:
                    row = (read(), fixed or read())
                if min(row) < 1 or (fixed is None and row[1] < 3):
                    raise ValueError("invalid card, quantity or owner")
                result.append(row)
        if sum(row[1] for row in result) > 100:
            raise ValueError("too many cards")
        return tuple(result)

    if (read(), read()) != (0, 1):
        raise ValueError("invalid deckstring header")
    fmt, heroes, hero = read(), read(), read()
    if fmt not in range(1, 5) or heroes != 1 or hero == 0:
        raise ValueError("invalid format or hero")
    main = entries(False)
    marker = next(data, None)
    sides = entries(True) if marker == 1 else ()
    if marker not in (None, 0, 1) or next(data, None) is not None:
        raise ValueError("invalid sideboard block or trailing bytes")
    if not main or any(owner not in dict(main) for _, _, owner in sides):
        raise ValueError("empty deck or missing sideboard owner")
    deck = Deck(fmt, hero, main, sides)
    if encode(deck, marker) != code:
        raise ValueError("deckstring does not round-trip")
    return deck


def encode(deck, marker=0):
    data = bytearray()

    def put(n):
        while n >= 128:
            data.append((n & 127) | 128)
            n >>= 7
        data.append(n)

    def entries(rows, side):
        for group in (1, 2, 3):
            selected = [r for r in rows if min(r[1], 3) == group]
            put(len(selected))
            for card, qty, *owner in selected:
                if side and group == 3:
                    put(qty)
                put(card)
                if side:
                    put(owner[0])
                elif group == 3:
                    put(qty)

    for number in (0, 1, deck.format, 1, deck.hero):
        put(number)
    entries(deck.main, False)
    if deck.sides or marker == 1:
        put(1)
        entries(deck.sides, True)
    elif marker is not None:
        put(0)
    return base64.b64encode(data).decode("ascii")


def requests(pool):
    """Validate structure before passing plain codes to the simulator."""
    if not isinstance(pool, dict) or len(pool) < 2:
        raise ValueError("expected at least two labeled decks")
    rows = []
    for i, (label, code) in enumerate(pool.items(), 1):
        if not label.strip() or decode(code).format != 2:
            raise ValueError(f"row {i}: expected a label and a standard deck")
        rows.append(dict(rank=i, arch=label, title="", date="", code=code))
    return rows


def checked_pool(pool, validation, near):
    """Use simulator hero classes (including skins) and expanded main decks."""
    if type(near) is not int or near < 0:
        raise ValueError("invalid variant distance")
    rows = requests(pool)
    if not isinstance(validation, list) or len(validation) != len(rows):
        raise ValueError("missing or extra validation results")
    mains, heroes, keys = {}, {}, {}
    errors = []
    for row, result in zip(rows, validation):
        label = row["arch"]
        if any(result.get(k) != v for k, v in row.items()):
            raise ValueError("validation results do not match this ordered pool")
        if result.get("ok") is not True:
            errors.append(f"{label}: {result.get('error', 'rejected')}")
            continue
        hero, cards = result.get("heroClass"), result.get("cards")
        if not isinstance(hero, str) or not hero or not isinstance(cards, list) or not cards:
            raise ValueError(f"{label}: missing hero or main deck")
        if not all(isinstance(c, str) and c for c in cards):
            raise ValueError(f"{label}: invalid card identifier")
        sides = Counter()
        deck = decode(row["code"])
        if len(cards) < sum(n for _, n in deck.main):
            raise ValueError(f"{label}: missing main cards")
        for card, qty, owner in deck.sides:
            sides[owner, card] += qty
        heroes[label], mains[label] = hero, Counter(cards)
        exact = [hero, sorted(mains[label].items()), sorted(sides.items())]
        keys[label] = hashlib.sha256(json.dumps(exact).encode()).hexdigest()
    if errors:
        raise ValueError("rejected decks: " + " | ".join(errors))

    # Connected components, including bridges through unselected decks.
    families = dict(keys)
    for i, name in enumerate(pool):
        for other in list(pool)[:i]:
            if heroes[name] != heroes[other]:
                continue
            a, b = mains[name], mains[other]
            if max((a - b).total(), (b - a).total()) <= near:
                x, y = families[name], families[other]
                if x != y:
                    for label, family in families.items():
                        if family == max(x, y):
                            families[label] = min(x, y)
    return keys, families
