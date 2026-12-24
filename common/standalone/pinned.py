"""Unpack a model's pinned archives, and edit and build the C++ in them, with the standard library only."""

import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# `src/mapped_gguf.hpp` in every port
MAPPED_GGUF = """\
#pragma once

#include <ggml-backend.h>
#include <gguf.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <filesystem>

// A GGUF file mapped for reading. The backend reads the tensors from it, not from a copy.
class mapped_gguf {
    void * data = MAP_FAILED;
    std::size_t size = 0;
    ggml_backend_buffer_t buffer = nullptr;

public:
    ~mapped_gguf() {
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
        if (data != MAP_FAILED) munmap(data, size);
    }

    // Places the tensors that `gguf_init_from_file` made. Returns the error, or null.
    const char * place(const std::filesystem::path & path, const gguf_context * file, ggml_context * tensors,
                       ggml_backend_t backend) {
        size = std::filesystem::file_size(path);
        const int descriptor = open(path.c_str(), O_RDONLY);
        if (descriptor >= 0) {
            data = mmap(nullptr, size, PROT_READ, MAP_SHARED, descriptor, 0);
            close(descriptor);
        }
        if (data == MAP_FAILED) return "cannot map the GGUF file";
        buffer = ggml_backend_dev_buffer_from_host_ptr(
            ggml_backend_get_device(backend), data, size, ggml_get_max_tensor_size(tensors));
        if (buffer == nullptr) return "cannot place the GGUF file on the backend";
        for (std::int64_t index = 0; index < gguf_get_n_tensors(file); ++index) {
            const std::size_t offset = gguf_get_data_offset(file) + gguf_get_tensor_offset(file, index);
            if (offset + gguf_get_tensor_size(file, index) > size) return "GGUF tensor data is truncated";
            auto * tensor = ggml_get_tensor(tensors, gguf_get_tensor_name(file, index));
            if (ggml_backend_tensor_alloc(buffer, tensor, static_cast<char *>(data) + offset) != GGML_STATUS_SUCCESS)
                return "cannot place a GGUF tensor on the backend";
        }
        return nullptr;
    }
};
"""


# ggml compiles its Metal kernels from their source at the first use in a process, which takes 6 s whenever Metal's
# shader cache does not hold the result. The build compiles them as well, with Xcode's Metal compiler, for a GPU with
# ggml's two optional features, as this machine's has. Another GPU compiles the source.
METAL, KERNELS = "ggml/src/ggml-metal", "${METALLIB_SOURCE_EMBED}"
BUILT_KERNELS = {
    f"{METAL}/CMakeLists.txt": (
        (
            '        COMMAND echo "_ggml_metallib_end:"                      >> "${METALLIB_EMBED_ASM}"\n',
            f"""\
        COMMAND echo "_ggml_metallib_end:"                      >> "${{METALLIB_EMBED_ASM}}"
        COMMAND xcrun -sdk macosx metal -DGGML_METAL_HAS_BF16=1 -DGGML_METAL_HAS_TENSOR=1 -DGGML_METAL_EMBED_LIBRARY=1
                -w -c "{KERNELS}" -o "{KERNELS}.air"
        COMMAND xcrun -sdk macosx metallib "{KERNELS}.air" -o "{KERNELS}lib"
        COMMAND echo ".globl _ggml_metallib_built_start"        >> "${{METALLIB_EMBED_ASM}}"
        COMMAND echo "_ggml_metallib_built_start:"              >> "${{METALLIB_EMBED_ASM}}"
        COMMAND echo .incbin "\\"{KERNELS}lib\\""                >> "${{METALLIB_EMBED_ASM}}"
        COMMAND echo ".globl _ggml_metallib_built_end"          >> "${{METALLIB_EMBED_ASM}}"
        COMMAND echo "_ggml_metallib_built_end:"                >> "${{METALLIB_EMBED_ASM}}"
""",
        ),
    ),
    f"{METAL}/ggml-metal-device.m": (
        (
            "(ggml_metallib_end-ggml_metallib_start) encoding:NSUTF8StringEncoding];\n",
            """\
(ggml_metallib_end-ggml_metallib_start) encoding:NSUTF8StringEncoding];

        extern const char ggml_metallib_built_start[];
        extern const char ggml_metallib_built_end[];
        if (ggml_metal_device_get_props(dev)->has_bfloat && ggml_metal_device_get_props(dev)->has_tensor) {
            dispatch_data_t built = dispatch_data_create(ggml_metallib_built_start,
                (size_t)(ggml_metallib_built_end-ggml_metallib_built_start), nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            library = [device newLibraryWithData:built error:&error];
#if !__has_feature(objc_arc)
            dispatch_release(built);
#endif
            if (error) library = nil;
            error = nil;
        }
""",
        ),
    ),
}


def unpacked(model: Path, name: str, archives: str = "code") -> Path:
    """GitHub's `COMMIT.tar.gz` in the model's folder `archives`, unpacked as `artifacts/NAME-COMMIT`."""
    (archive,) = (model / archives).glob("*.tar.gz")
    into = model / "artifacts"
    source = into / f"{name}-{archive.name.removesuffix('.tar.gz')}"
    if not source.exists():
        into.mkdir(exist_ok=True)
        # Unpack beside the destination, then rename, so an interrupted unpack leaves no such folder.
        with tempfile.TemporaryDirectory(dir=into) as scratch, tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
            Path(scratch, source.name).rename(source)
    return source


def edit(source: Path, edits) -> None:
    """`edits` has each file's edits as (old, new) or (old, new, count), where `old` must occur `count` times, once
    by default. A pair as `old` names the text from its first string through the next occurrence of its second.
    """
    for file, changes in edits.items():
        text = (source / file).read_text()
        for old, new, *count in changes:
            span = ".*?".join(map(re.escape, [old] if isinstance(old, str) else old))
            text, found = re.subn(span, lambda _, new=new: new, text, flags=re.DOTALL)
            if [found] != (count or [1]):
                sys.exit(f"{file} no longer holds the lines an edit replaces: {old}")
        (source / file).write_text(text)


def build(source: Path, target: str, options: dict[str, str]) -> Path:
    """Build the target with Apple's compiler, and return the build's folder, which is beside the source's."""
    built = source.with_name("build")
    shutil.rmtree(built, ignore_errors=True)
    options = {
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_C_COMPILER": "/usr/bin/clang",
        "CMAKE_CXX_COMPILER": "/usr/bin/clang++",
        "CMAKE_POSITION_INDEPENDENT_CODE": "ON",
    } | options
    defines = [f"-D{key}={value}" for key, value in options.items()]
    subprocess.run(["cmake", "-S", source, "-B", built, "-G", "Ninja", *defines], check=True)
    subprocess.run(["cmake", "--build", built, "--target", target], check=True)
    return built


def port(
    model: Path, name: str, edits, options: dict[str, str], node: str, notices: tuple[str, ...], links: dict[str, str]
) -> tuple[Path, Path, Path]:
    """Write `node`'s folder: the library of a C++ port on ggml, with links to the model's weights. Return it with the
    port's source and build."""
    source, folder = model / "artifacts" / name, model / "artifacts" / node
    shutil.rmtree(source, ignore_errors=True)
    unpacked(model, name).rename(source)
    unpacked(model, "ggml", "weights/ggml").rename(source / "ggml")
    (source / "src" / "mapped_gguf.hpp").write_text(MAPPED_GGUF)
    edit(source, BUILT_KERNELS)
    edit(source, edits)
    target = folder.suffix[1:]
    built = build(source, target, {"GGML_OPENMP": "OFF"} | options)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    file = f"lib{target}.dylib"
    shutil.copy2((built / file).resolve(), folder / file)
    for notice in notices:
        shutil.copy2(source / notice, folder / notice)
    for link, weights in links.items():
        (folder / link).symlink_to((model / "weights" / weights).resolve(strict=True))
    print(f"{file} {(folder / file).stat().st_size / 2**20:.1f} MB")
    return folder, source, built
