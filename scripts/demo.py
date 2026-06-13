#!/usr/bin/env python
"""Run the trade_bot showcase and write artifacts to ./artifacts.

Equivalent to ``python -m trade_bot demo --outdir artifacts``. Kept as a script so
the demo is one obvious command for newcomers.

PAPER TRADING ONLY — fake money. See SAFETY.md.
"""

from __future__ import annotations

import sys

from trade_bot.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo", "--outdir", "artifacts"] + sys.argv[1:]))
