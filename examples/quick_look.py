"""The example of the README: made-up vibration of a motor that starts to pulse.

Run it::

    python examples/quick_look.py [OUT_DIR]

It prints the table and saves the four figures of the README to OUT_DIR (default: here;
``docs/images`` renews those of the README): ``quick_look.png``, ``quick_look_motor.png``,
``quick_look_rhythm.png`` and ``quick_look_replay.png``.
Needs tingescan only.
"""

import sys
from pathlib import Path

import numpy as np

import tingescan as tg

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)

# 300 records of 2048 samples from 3 sensors; the motor starts to pulse at record 200
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 2048, 3))
pulse = 1 + np.sin(2 * np.pi * 40 * np.arange(2048) / 1000)
for i in range(200, 300):
    X[i, :, 1] *= 1 + (i - 200) / 100 * pulse

scan = tg.scan(X, usual=100, names=["pump", "motor", "fan"], fs=1000)
print(scan)
scan.plot().savefig(out / "quick_look.png", dpi=150)
scan.plot("motor").savefig(out / "quick_look_motor.png", dpi=150)
scan.compare("motor", "rhythm").savefig(out / "quick_look_rhythm.png", dpi=150)
scan.replay("motor").savefig(out / "quick_look_replay.png", dpi=150)
