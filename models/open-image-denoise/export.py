"""Regenerate `artifacts/`: the release unpacked, and `image-denoise.oidn`, a link to its `lib` folder.

The folder has the library, its Metal and CPU devices, and the trained filters inside them.
"""

import shutil
import tarfile
from pathlib import Path

HERE = Path(__file__).parent
ARTIFACTS = HERE / "artifacts"
RELEASE = "oidn-2.5.1.arm64.macos"


def main() -> None:
    shutil.rmtree(ARTIFACTS / RELEASE, ignore_errors=True)
    with tarfile.open(HERE / "weights" / f"{RELEASE}.tar.gz") as release:
        release.extractall(ARTIFACTS, filter="data")
    link = ARTIFACTS / "image-denoise.oidn"
    link.unlink(missing_ok=True)
    link.symlink_to(Path(RELEASE) / "lib")


if __name__ == "__main__":
    main()
