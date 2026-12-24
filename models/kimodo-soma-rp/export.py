"""Regenerate `artifacts/text2motion.kimodo`: LocalAI's C++ port of the model, built here, with its weights.

The folder has `libkimodo.dylib`, the motion model's weights, the text encoder's weights and tokenizer, and the
skeleton. The first edits run the port on Metal and link ggml statically, so it cannot conflict with the ggml the app
loads. The others shorten a run.
The build needs CMake and Ninja (`brew install cmake ninja`), Apple's compiler, and Xcode's Metal compiler.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned

OPTIONS = {"KIMODO_ENABLE_VULKAN": "OFF", "KIMODO_BUILD_TESTS": "OFF", "BUILD_TESTING": "OFF"}
WEIGHTS = {
    "motion.gguf": "models/kimodo-soma-rp-v1.1-f32.gguf",
    "text.gguf": "text/Llama-3-Kimodo-Q4_K_M.gguf",
    "tokenizer.gguf": "text/tokenizer.gguf",
}


def on_gpu(held: str) -> tuple[str, str]:
    """Try ggml's GPU device, Metal here, before the CPU unless KIMODO_BACKEND is cpu."""
    processor = f"    if (!{held}) {{\n        {held} = ggml_backend_cpu_init();"
    gpu = f"""\
    if (const char *choice = std::getenv("KIMODO_BACKEND"); !choice || std::string_view(choice) != "cpu")
        {held} = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
"""
    return processor, gpu + processor


EDITS = {
    "CMakeLists.txt": (
        ("set(BUILD_SHARED_LIBS ON", "set(BUILD_SHARED_LIBS OFF"),
        ("add_library(kimodo src/capi.cpp", "add_library(kimodo SHARED src/capi.cpp"),
    ),
    "src/denoiser.cpp": (
        # ggml's Metal product steps through the input width in sequence, whatever the count of tokens, so a product
        # of few tokens leaves most of the GPU idle. Multiply parts of the width at once, as a batch, and add them: up
        # to 8 parts, of 128 or more, in at most 1,024 thread groups.
        (
            "thread_local std::vector<std::pair<ggml_tensor *, std::span<const float>>> inputs;\n",
            """\
thread_local std::vector<std::pair<ggml_tensor *, std::span<const float>>> inputs;
thread_local bool on_gpu = false;
""",
        ),
        (
            "    const int seq = prefix_tokens + static_cast<int>(frames);\n",
            """\
    on_gpu = ggml_backend_dev_type(ggml_backend_get_device(w.backend())) == GGML_BACKEND_DEVICE_TYPE_GPU;
    const int seq = prefix_tokens + static_cast<int>(frames);
""",
        ),
        (
            "    auto *y=ggml_mul_mat(ctx,w,x);\n",
            """\
    const int64_t groups = ((x->ne[1] + 31) / 32) * ((w->ne[1] + 63) / 64) * x->ne[2];
    int64_t parts = 1;
    // ggml computes a product of eight tokens or fewer with another kernel.
    while (on_gpu && x->ne[1] > 8 && parts < 8 && w->ne[0] % (256 * parts) == 0 && groups * parts * 2 <= 1024)
        parts *= 2;
    const int64_t part = w->ne[0] / parts;
    auto *y = ggml_mul_mat(ctx,
        ggml_view_4d(ctx, w, part, w->ne[1], 1, parts, w->nb[1], w->nb[2], size_t(part) * w->nb[0], 0),
        ggml_view_4d(ctx, x, part, x->ne[1], x->ne[2], parts, x->nb[1], x->nb[2], size_t(part) * x->nb[0], 0));
""",
        ),
        (
            "    return ggml_add(ctx,y,ggml_repeat(ctx,bias,y));\n",
            """\
    auto *sum = ggml_view_3d(ctx, y, y->ne[0], y->ne[1], y->ne[2], y->nb[1], y->nb[2], 0);
    for (size_t i = 1; i < size_t(parts); ++i)
        sum = ggml_add(ctx, sum, ggml_view_3d(ctx, y, y->ne[0], y->ne[1], y->ne[2], y->nb[1], y->nb[2], i * y->nb[3]));
    return ggml_add(ctx, sum, bias);
""",
        ),
        # Broadcast biases and scales, and drop two copies from the attention, so a layer is fewer stages on the GPU.
        ("ggml_repeat(ctx,scale,n)", "scale"),
        ("ggml_repeat(ctx,bias,n)", "bias"),
        ("ggml_cont(ctx, ggml_permute(ctx, value, 0, 2, 1, 3))", "ggml_permute(ctx, value, 0, 2, 1, 3)"),
        (
            "ggml_soft_max(ctx, ggml_scale(ctx, scores, 1.f/std::sqrt(float(head_width))))",
            "ggml_soft_max_ext(ctx, scores, nullptr, 1.f/std::sqrt(float(head_width)), 0.f)",
        ),
        (
            "ggml_mul_mat(ctx, probability, ggml_cont(ctx, ggml_transpose(ctx, v)))",
            "ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), probability)",
        ),
        ("        values = ggml_cont(ctx, ggml_transpose(ctx, values));\n", ""),
        # The graph of a whole transformer without packed attention has over 2,048 nodes.
        ("auto *graph=ggml_new_graph(ctx);", "auto *graph=ggml_new_graph_custom(ctx, 8192, false);"),
        # Run a transformer as one graph. The port ran one for the inputs, one for each eight layers and one for the
        # output, and read the state back to the CPU between them.
        (
            "    auto state_result = run_graph(0, setup_context, size_t(width)*seq*batch,\n",
            """\
    if (cached) {
        if (embedding_changed) cached->last_embedding.assign(embedding.begin(), embedding.end());
        if (headings_changed) cached->last_headings.assign(headings.begin(), headings.end());
    }
    const size_t outdim = size_t(weight(w,p+"output_linear.bias")->ne[0]);
    auto result = run_graph(0, setup_context, outdim*frames*batch,
""",
        ),
        (
            (
                "            return ggml_add(ctx,x,ggml_repeat(ctx,pos,x));\n",
                "            auto *all = input(ctx,state,width,seq,int(batch));\n",
            ),
            """\
            auto *all = ggml_add(ctx,x,pos);
            for (int i=0; i<16; ++i)
                all=layer(ctx,all,w,p+"seqTransEncoder.layers."+std::to_string(i)+".",seq,int(batch));
""",
        ),
        # Without constraints, run the text and the unconditional branch only: the constraint branch has the
        # unconditional one's inputs, so its term is zero.
        ("empty(frames*weights.motion_dim(), 0.f)", "empty"),
        (
            "    if (observed.size()!=frames*dim || observed_mask.size()!=frames*dim ||",
            """\
    const bool constrained=!observed.empty();
    if ((constrained && observed.size()!=frames*dim) || observed_mask.size()!=observed.size() ||""",
        ),
        ("constexpr size_t cfg_batch=3;", "const size_t cfg_batch=constrained ? 3 : 2;"),
        ("if (b==1)", "if (constrained && b==1)", 2),
        ("(*all)[2*result.size()+i]", "(*all)[(cfg_batch-1)*result.size()+i]", 3),
    ),
    # Map the two weight files. The port read each into memory of its own, and the text encoder again for each prompt.
    "src/ggml_weights.hpp": (
        ("#include <vector>\n", '#include <vector>\n\n#include "mapped_gguf.hpp"\n'),
        ("    ggml_backend_buffer *buffer_ = nullptr;\n", "    mapped_gguf mapped_;\n"),
    ),
    "src/ggml_weights.cpp": (
        on_gpu("result->backend_"),
        (
            (
                "    result->buffer_ = ",
                'if (!result->buffer_) return std::unexpected("GGML motion weight allocation failed");\n',
            ),
            """\
    if (const char *error = result->mapped_.place(path, result->gguf_, result->context_, result->backend_))
        return std::unexpected(error);
""",
        ),
        (("    std::ifstream input(", "    std::vector<char> scratch(8U*1024U*1024U);\n"), ""),
        (("        const size_t bytes=ggml_nbytes(tensor), offset=", "done+=chunk;\n        }\n"), ""),
        ("    if (buffer_) ggml_backend_buffer_free(buffer_);\n", ""),
    ),
    "src/llm_text_encoder.cpp": (
        ('#include "llm_tokenizer.hpp"\n', '#include "llm_tokenizer.hpp"\n#include "mapped_gguf.hpp"\n'),
        on_gpu("result->impl_->backend"),
        ("    std::ifstream stream;\n", "    mapped_gguf mapped;\n"),
        (
            "open_monolithic(const std::filesystem::path &path)",
            "open_monolithic(const std::filesystem::path &path, ggml_backend_t backend)",
        ),
        ("open_monolithic(path);", "open_monolithic(path, result->impl_->backend);"),
        (
            ("    result->stream.open(", 'cannot reopen monolithic text model");\n'),
            """\
    if (const char *error = result->mapped.place(path, result->file, result->catalog, backend))
        throw std::runtime_error(error);
""",
        ),
        # A component's tensors are views of the file's.
        ("                                          ggml_backend_t backend,\n", ""),
        ("open_component(*monolithic, backend, ", "open_component(*monolithic, ", 3),
        (
            "    for (const auto &[full_name, short_name] : selected) {\n        auto *source = ",
            """\
    size_t total_bytes = 0;
    for (const auto &[full_name, short_name] : selected) {
        auto *source = """,
        ),
        (
            ("        auto *tensor = ggml_dup_tensor(", "            done += count;\n        }\n"),
            """\
        auto *tensor = ggml_view_tensor(result->ctx, source);
        ggml_set_name(tensor, short_name.c_str());
        if (ggml_backend_view_init(tensor) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("cannot place monolithic text tensor");
        total_bytes += ggml_nbytes(tensor);
""",
        ),
    ),
}

# Print the model's skeleton, one joint per line: name, parent index, offset from the parent.
SKELETON = """
#include "skeleton.hpp"
#include <cstdio>
int main() {
    using namespace kimodo::detail;
    for (std::size_t j = 0; j < soma30_names.size(); ++j)
        std::printf("%.*s %d %.9g %.9g %.9g\\n", int(soma30_names[j].size()), soma30_names[j].data(), soma30_parents[j],
                    double(soma30_offsets[j][0]), double(soma30_offsets[j][1]), double(soma30_offsets[j][2]));
}
"""


def main() -> None:
    folder, source, build = pinned.port(
        HERE, "kimodo.cpp", EDITS, OPTIONS, "text2motion.kimodo", ("LICENSE", "NOTICE"), WEIGHTS
    )
    program = build / "skeleton"
    (build / "skeleton.cpp").write_text(SKELETON)
    compile_ = ["/usr/bin/clang++", "-std=c++23", f"-I{source / 'src'}", build / "skeleton.cpp", "-o", program]
    subprocess.run(compile_, check=True)
    (folder / "soma30.skeleton").write_text(subprocess.check_output([program], text=True))


if __name__ == "__main__":
    main()
