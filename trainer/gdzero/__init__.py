"""GDZero trainer."""

import os
import sys

# Linux laptop (ROCm torch): the RX 6700S is gfx1032, which ROCm's torch wheels don't ship
# kernels for; it runs the gfx1030 kernels with this override (without it torch dumps core on
# the first GPU op). Device 0 is the RX 6700S, device 1 the Radeon 680M iGPU (gfx1035, slower,
# shares RAM): hide the iGPU. Set either variable yourself to override (e.g. other hardware).
# Must happen before torch initialises HIP, so here, before any submodule imports torch.
if sys.platform == "linux":
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
