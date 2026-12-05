#!/usr/bin/env python3
"""Body text of Aozora Bunko files, for building DLL's tables.

    find aozorabunko_text/cards -name '*.txt' | python3 tools/aozora-text.py > aozora.txt

Reads Shift_JIS (CP932) files named on standard input and prints their
body in UTF-8: without the title block, the notation notes, the colophon,
ruby (《》, ｜) and editor's notes (［＃］). Works in historical kana
orthography (ゐ, ゑ) are skipped: they would teach spellings nobody types.
"""

import re
import sys

RUBY = re.compile(r"《[^》]*》|｜|［＃[^］]*］|※")


def body(text):
    lines = text.splitlines()
    dashes = [i for i, l in enumerate(lines[:60]) if l.startswith("-----")]
    start = dashes[1] + 1 if len(dashes) >= 2 else 3
    end = next((i for i, l in enumerate(lines) if l.startswith("底本：")), len(lines))
    return "\n".join(RUBY.sub("", l).strip() for l in lines[start:end])


def main():
    for path in sys.stdin:
        try:
            with open(path.strip(), encoding="cp932", errors="replace") as f:
                text = body(f.read())
        except OSError as e:
            print(f"aozora-text: {e}", file=sys.stderr)
            continue
        if text.count("ゐ") + text.count("ゑ") > 5:
            continue
        print("\n".join(l for l in text.splitlines() if l))


if __name__ == "__main__":
    main()
