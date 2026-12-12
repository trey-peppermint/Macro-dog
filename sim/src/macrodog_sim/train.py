# SPDX-License-Identifier: Apache-2.0

"""mjlab + rsl_rl entry. Defaults to the flat velocity task.

Requires the ``train`` extra (mjlab==1.6.0 and the rsl_rl version it pins).
This process is the GPU training path. CI uses ``macrodog_sim.smoke``.
"""

from __future__ import annotations

import sys

DEFAULT_TASK = "MacroDog-Velocity-Flat"


def main(argv: list[str] | None = None) -> None:
    from macrodog_sim.tasks.velocity.mjlab_task import register

    register()
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0].startswith("-"):
        args = [DEFAULT_TASK, *args]
    sys.argv = [sys.argv[0], *args]
    from mjlab.scripts.train import main as mjlab_main

    mjlab_main()


if __name__ == "__main__":
    main()
