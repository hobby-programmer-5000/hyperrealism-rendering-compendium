#!/usr/bin/env python3
"""Pack Study #35 360K-droplet GPU hydraulic erosion maps into compact 512x512 WebGL2 textures."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

IN_DIR = Path("/workspace/outputs/study35")
OUT_DIR = Path("/workspace/outputs/study37")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    h = np.load(IN_DIR / "eroded_height.npy")  # (1024, 1024) float32 [0, 1]
    t = np.load(IN_DIR / "tree_mask.npy")      # (1024, 1024) float32 [0, 1]
    flow = np.asarray(Image.open(IN_DIR / "eroded_flow.png").convert("L"), dtype=np.float32) / 255.0
    alb = Image.open(IN_DIR / "eroded_biome_albedo.png").convert("RGB")

    # Downsample smoothly to 512x512 for compact self-contained WebGL2 HTML (~280 KB total!)
    h512 = np.asarray(Image.fromarray((h * 65535.0).clip(0, 65535).astype(np.uint16)).resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint16)
    f512 = np.asarray(Image.fromarray((flow * 255.0).clip(0, 255).astype(np.uint8)).resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
    t512 = np.asarray(Image.fromarray((t * 255.0).clip(0, 255).astype(np.uint8)).resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)

    # Pack 16-bit height into R (high byte) + G (low byte), flow into B, treeline into A (lossless PNG)
    r_hi = (h512 >> 8).astype(np.uint8)
    g_lo = (h512 & 0xFF).astype(np.uint8)
    packed = np.stack([r_hi, g_lo, f512, t512], axis=-1)
    Image.fromarray(packed, mode="RGBA").save(OUT_DIR / "alpine_eroded_packed_512.png", optimize=True)

    alb.resize((512, 512), Image.Resampling.LANCZOS).save(OUT_DIR / "alpine_albedo_512.jpg", quality=92, optimize=True)
    print("[Study 37 Pack] Saved packed height/flow/tree PNG and biome albedo JPG.")


if __name__ == "__main__":
    main()
