"""Extract observations or locate the initial state. No corpus generator is imported."""
import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

MASK = 0xFFFFFFFF
STEP = 0x6D2B79F5
COLS = ["day", "rice", "salt", "wine", "地点", "天气", "晨", "晨二", "晨三"]
DATE = re.compile(r"　　永嘉[^　]+年[^　]+月[^　]+　([^　]+)　([^　]+)")
PRICE = re.compile(r"　　〔时价〕米一斗(\d+)文，盐一斤(\d+)文，酒一盏(\d+)文。")
LIMIT = 60


def extract(source, output):
    rows, counts = [], [Counter() for _ in range(3)]
    header = None
    with source.open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if len(rows) < LIMIT:
                m = DATE.fullmatch(line)
                if m:
                    header = dict(zip(COLS[4:6], m.groups()))
                m = re.fullmatch(r"　　〔(晨|晨二|晨三)〕(.+)", line)
                if m and header is not None:
                    header[m[1]] = m[2]
            if not line.startswith("　　〔时价〕"):
                continue
            m = PRICE.fullmatch(line)
            if not m:
                raise ValueError(f"Unrecognized price line: {line}")
            prices = list(map(int, m.groups()))
            for count, value in zip(counts, prices):
                count[value] += 1
            if len(rows) < LIMIT:
                if header is None or any(k not in header for k in COLS[4:]):
                    raise ValueError("Missing daily header")
                rows.append([len(rows) + 1, *prices, *(header[k] for k in COLS[4:])])
                header = None
    if len(rows) != LIMIT:
        raise ValueError("Need the first 60 daily records")
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerows([COLS, *rows])
    print("price records:", sum(counts[0].values()))
    for label, count in zip(COLS[1:4], counts):
        print(label, "min/max/distinct:", min(count), max(count), len(count))


def scramble(x):
    x = ((x ^ (x >> 15)) * (x | 1)) & MASK
    x ^= (x + (x ^ (x >> 7)) * (x | 61)) & MASK
    return (x ^ (x >> 14)) & MASK


class Stream:
    def __init__(self, state):
        self.state = state

    def draw(self, size):
        self.state = (self.state + STEP) & MASK
        return scramble(self.state) * size >> 32

    def pick(self, size, used=()):
        for _ in range(17):
            item = self.draw(size)
            if item not in used:
                break
        return item

    def distinct(self, size, count, used=()):
        result = list(used)
        for _ in range(count):
            result.append(self.pick(size, result))
        return result


def next_header(rice_state):
    """Advance through the END of an early diary entry, using pool sizes only."""
    r = Stream(rice_state)
    r.draw(45)  # salt
    r.draw(12)  # wine
    r.distinct(20, 1 + r.draw(2))  # 言语
    notes = r.distinct(7, 2)  # 记、记二
    r.distinct(7, 2 + r.draw(2))  # 记三
    r.distinct(7, 2, notes)  # 记四、夜记 exclude the two earlier notes
    r.draw(14)  # 梦
    r.draw(9)  # 夜
    first = r.draw(14)  # 琐记, three clauses
    r.draw(10)
    r.pick(14, [first])
    if r.draw(1 << 32) * 100 < 45 * (1 << 32):
        r.draw(9)  # 附
    return r.state  # state immediately BEFORE drawing tomorrow's place


def opening(state):
    r = Stream(state)
    place, weather = r.draw(8), r.draw(8)
    first, second = r.distinct(14, 2)
    return place, weather, first, second, r.draw(6)


def price_bins(s):
    r = Stream(s)
    return scramble(s) * 59 >> 32, r.draw(45), r.draw(12)


def price_layers(first, prices):
    if price_bins(first) != prices[0]:
        raise ValueError("Starting state disagrees with day 1")
    layers = [{first}]
    for d, price in enumerate(prices[1:], 2):
        found = set()
        for prev in layers[-1]:
            for gap in range(3, 513):
                candidate = (prev + STEP * gap) & MASK
                if price_bins(candidate) == price:
                    found.add(candidate)
        if not found:
            raise ValueError(f"No price match on day {d}")
        layers.append(found)
    return layers


def locate(path, first):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames != COLS:
            raise ValueError("Invalid observation header")
        rows = list(reader)
    if [int(row["day"]) for row in rows] != list(range(1, LIMIT + 1)):
        raise ValueError("Expected observations for days 1 through 60")
    prices = [tuple(int(row[k]) - low for k, low in zip(COLS[1:4], (28, 18, 3)))
              for row in rows]
    layers = price_layers(first, prices)
    # The two morning draws use the same 14-item vocabulary.
    tables = [{} for _ in range(4)]
    columns = list(zip(COLS[4:], (0, 1, 2, 2, 3)))
    for day in range(2, 31):
        states = layers[day - 2]
        if len(states) != 1:
            continue
        ranks = opening(next_header(next(iter(states))))
        for (col, table_id), rank in zip(columns, ranks):
            table = tables[table_id]
            word = rows[day - 1][col]
            if table.setdefault(rank, word) != word or len(set(table.values())) != len(table):
                raise ValueError(f"Inconsistent rank-to-text mapping on day {day}")
    print("vocabulary coverage (place, weather, activity, morning 3):",
          [len(t) for t in tables])
    hits = []
    for calls in range(1, 513):
        seed = (first - calls * STEP) & MASK
        ranks = opening(seed)
        # A missing rank or word must not rule out a possible assignment.
        possible = [t.copy() for t in tables]
        for (col, table_id), rank in zip(columns, ranks):
            t = possible[table_id]
            if t.setdefault(rank, rows[0][col]) != rows[0][col] or len(set(t.values())) != len(t):
                break
        else:
            hits.append((calls, seed))
    print("day 1 candidates (draw number of rice, seed):", hits)
    if len(hits) != 1:
        raise ValueError("First header did not select a unique seed in the search window")
    checked = unknown = ambiguous = 0
    for day in range(31, 61):
        states = layers[day - 2]
        if len(states) != 1:
            ambiguous += 1
            continue
        ranks = opening(next_header(next(iter(states))))
        for (col, table_id), rank in zip(columns, ranks):
            word = tables[table_id].get(rank)
            if word is None:
                unknown += 1
            elif word != rows[day - 1][col]:
                raise ValueError(f"Holdout mismatch on day {day}: {col}")
            else:
                checked += 1
    print(f"days 31–60: {checked} held-out fields match, {unknown} unseen ranks, "
          f"{ambiguous} days skipped for ambiguous price alignment")
    print("seed =", hits[0][1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ex = commands.add_parser("extract")
    ex.add_argument("source", type=Path)
    ex.add_argument("output", type=Path)
    loc = commands.add_parser("locate")
    loc.add_argument("observations", type=Path)
    loc.add_argument("first_rice_state", type=int, nargs="?",
                     help="omit to read price_search output on stdin")
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.source, args.output)
    else:
        first = args.first_rice_state
        if first is None:
            matches = re.findall(r"^first_rice_state=(\d+)$", sys.stdin.read(), re.MULTILINE)
            if len(matches) != 1:
                parser.error("Expected one first_rice_state line from price_search")
            first = int(matches[0])
        if not 0 <= first <= MASK:
            parser.error("State must be an unsigned 32-bit integer")
        locate(args.observations, first)
