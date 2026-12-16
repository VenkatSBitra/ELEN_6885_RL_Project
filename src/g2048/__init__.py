"""g2048: reinforcement learning on 2048.

Game variant (spawn ratio)
--------------------------
The probability that a spawned tile is a 4 (standard game: 0.1) is a process-level constant
read from the environment variable ``G2048_P4`` (see ``env/bitboard.py``). The numba engine
compiles it in as a constant, so every non-standard value gets its own numba disk cache
(``.numba_cache/p4_<value>/``); otherwise cached machine code compiled for one spawn ratio
would silently be reused for another. ``scripts/train.py`` sets the variable from the ``p4``
config key before importing anything from this package.

Game variant (spawn cell)
-------------------------
``G2048_SPAWN=hash`` makes the spawn *cell* a deterministic hash of the afterstate (the tile value
stays random with P(4) = G2048_P4); with ``G2048_P4=0`` the game is fully deterministic after the
(random) initial board. Default ``random`` is the standard game. Also a compile-time constant.
"""

import os as _os
from pathlib import Path as _Path

_P4 = float(_os.environ.get("G2048_P4", "0.1"))
_SPAWN = _os.environ.get("G2048_SPAWN", "random")
if abs(_P4 - 0.1) > 1e-12 or _SPAWN != "random":
    import numba as _numba

    _tag = f"p4_{_P4:g}" + ("" if _SPAWN == "random" else f"_{_SPAWN}")
    _numba.config.CACHE_DIR = str(_Path(__file__).resolve().parents[2] / ".numba_cache" / _tag)
