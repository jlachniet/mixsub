"""Collect the source and license texts that must accompany the binaries.

Writes licensing/source and licensing/licenses. Runs on Ubuntu 24.04 in CI.
"""

import json
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from pathlib import Path

SOURCE = Path("licensing/source").resolve()
LICENSES = Path("licensing/licenses").resolve()

# When updating these, recheck the libraries bundled in the wheels and update
# the lists below to match.
AV = "19.2.0"
NUMPY = "2.6.0"

GITHUB = "https://github.com"
SOURCE_URLS = {
    f"PyAV-{AV}.tar.gz": f"{GITHUB}/PyAV-Org/PyAV/archive/refs/tags/v{AV}.tar.gz",
    # Bundled in the Windows av wheel, from MSYS2.
    "libiconv-1.19.1-1.src.tar.zst": "https://repo.msys2.org/mingw/sources/mingw-w64-libiconv-1.19.1-1.src.tar.zst",
    # Bundled in the Windows and Linux numpy wheels.
    "openblas-libs-0.3.34.481.7.tar.gz": f"{GITHUB}/MacPython/openblas-libs/archive/refs/tags/v0.3.34.481.7.tar.gz",
    "OpenBLAS-5137bb62.tar.gz": f"{GITHUB}/OpenMathLib/OpenBLAS/archive/5137bb62b4ca24fa88873809b845ffc18e601256.tar.gz",
}

# Other libraries bundled in the wheels, or by PyInstaller. The Ubuntu packages
# are only used for their copyright files.
UBUNTU_PACKAGES = [
    "gcc-14-base",
    "libbz2-1.0",
    "libc6",
    "libdrm2",
    "libffi8",
    "liblzma5",
    "libssl3t64",
    "libuuid1",
    "libxau6",
    "libxcb1",
    "libzstd1",
    "mingw-w64-common",
    "zlib1g",
]

LICENSE_NAME = re.compile(
    r"(licen[sc]e|copying|copyright|notice|patents)|(ftl|gplv2)\.txt$", re.IGNORECASE
)


def download(url: str, path: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as file:
        shutil.copyfileobj(response, file)


def download_sources(temp: Path) -> None:
    for name, url in SOURCE_URLS.items():
        download(url, SOURCE / name)

    python = platform.python_version()
    name = f"Python-{python}.tar.xz"
    download(f"https://www.python.org/ftp/python/{python}/{name}", SOURCE / name)

    with urllib.request.urlopen(f"https://pypi.org/pypi/numpy/{NUMPY}/json") as file:
        numpy = json.load(file)
    sdist = next(u for u in numpy["urls"] if u["packagetype"] == "sdist")
    download(sdist["url"], SOURCE / sdist["filename"])

    # PyAV names the pyav-ffmpeg release that its wheels were built from, and
    # pyav-ffmpeg has a script that downloads and verifies all of its sources.
    with tarfile.open(SOURCE / f"PyAV-{AV}.tar.gz") as tar:
        config = tar.extractfile(f"PyAV-{AV}/scripts/ffmpeg-latest.json").read()
    tag = json.loads(config)["url"].split("/")[-2]
    archive = SOURCE / f"pyav-ffmpeg-{tag}.tar.gz"
    download(f"{GITHUB}/PyAV-Org/pyav-ffmpeg/archive/refs/tags/{tag}.tar.gz", archive)
    with tarfile.open(archive) as tar:
        tar.extractall(temp, filter="data")
    repo = temp / f"pyav-ffmpeg-{tag}"
    subprocess.run([sys.executable, "scripts/grab.py"], cwd=repo, check=True)
    shutil.copytree(repo / "source", SOURCE, dirs_exist_ok=True)


def extract_licenses(tar: tarfile.TarFile) -> None:
    files = [member for member in tar if member.isfile()]
    licenses = [
        file
        for file in files
        if LICENSE_NAME.match(Path(file.name).name)
        and not file.name.endswith((".c", ".h", ".py"))
    ]
    if not licenses:
        # MSYS2 source packages contain the original source archive.
        for file in files:
            if ".tar." in file.name and not file.name.endswith(".sig"):
                with tarfile.open(fileobj=tar.extractfile(file)) as nested:
                    extract_licenses(nested)
                return
        # The header-only packages have their license in each header.
        licenses = [next(file for file in files if file.name.endswith(".h"))]
    for file in licenses:
        path = LICENSES / file.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(tar.extractfile(file).read())


def copy_ubuntu_licenses(temp: Path) -> None:
    # The copyright files refer to the full license texts in this folder.
    shutil.copytree("/usr/share/common-licenses", LICENSES / "common-licenses")
    subprocess.run(["apt-get", "download", *UBUNTU_PACKAGES], cwd=temp, check=True)
    for package in UBUNTU_PACKAGES:
        (deb,) = temp.glob(f"{package}_*.deb")
        root = temp / package
        subprocess.run(["dpkg-deb", "-x", deb, root], check=True)
        target = LICENSES / package
        target.mkdir()
        shutil.copy(root / "usr/share/doc" / package / "copyright", target)


def main() -> None:
    with open("pyproject.toml", "rb") as file:
        dependencies = tomllib.load(file)["project"]["dependencies"]
    assert dependencies == [f"av=={AV}", f"numpy=={NUMPY}"]

    temp = Path("licensing/temp").resolve()
    for path in (SOURCE, LICENSES, temp):
        path.mkdir(parents=True)
    download_sources(temp)
    for archive in SOURCE.iterdir():
        # This only contains build scripts, and has no license file.
        if not archive.name.startswith("pyav-ffmpeg-"):
            with tarfile.open(archive) as tar:
                extract_licenses(tar)
    copy_ubuntu_licenses(temp)
    shutil.rmtree(temp)


if __name__ == "__main__":
    main()
