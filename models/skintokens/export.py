"""Regenerate `artifacts/mesh2rig.skintokens`: `libskintokens.dylib`, LocalAI's C++ port, and three weight files.

Needs `brew install cmake ninja nlohmann-json`, Xcode's Metal compiler, and Apple's compiler: Homebrew's LLVM does not
build ggml against this system's headers. ggml is linked statically, so it cannot conflict with the ggml the app already
loads.
The edits to the port shorten a run.
"""

import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned

OPTIONS = {
    # Without Vulkan, ggml builds its Metal backend.
    "SKINTOKENS_ENABLE_VULKAN": "OFF",
    # The patches are for ggml's Vulkan backend.
    "SKINTOKENS_APPLY_GGML_PATCHES": "OFF",
    "SKINTOKENS_BUILD_TESTS": "OFF",
    "SKINTOKENS_CPU_ALL_VARIANTS": "OFF",
    "SKINTOKENS_DYNAMIC_BACKENDS": "OFF",
    "BUILD_SHARED_LIBS": "OFF",
}

# The token model's decode step. A beam's keys and values stay in the layout the attention reads, each step
# writes its own position into them, and the products read them through views: the port copied every beam's
# cache each step. The prefill positions, which the beams share, are stored once. A step's graph is allocated
# from memory reserved once, and a copy between beams does not hold up the next step.
GENERATOR = """\
class qwen_kv_generator {
    using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    using allocator_ptr = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;
    static constexpr std::size_t layer_count = 28U;

    struct layer_weights {
        ggml_tensor * attention_norm, * q, * k, * v, * q_norm, * k_norm, * o, * feed_norm, * gate, * up, * down;
    };
    struct key_values { ggml_tensor * keys, * values; };
    // Keys have a row a position and values a row a channel. The third dimension is the heads of every layer, and
    // the last the slots.
    struct cache {
        std::size_t positions = 0U;
        context_ptr context{nullptr, ggml_free};
        buffer_ptr buffer{nullptr, ggml_backend_buffer_free};
        key_values all{};
    };
    struct step_graph {
        ggml_cgraph * graph;
        ggml_tensor * mesh, * ids, * positions, * mask, * logits;
    };

public:
    qwen_kv_generator(const weight_component & weights, ggml_backend_t backend,
                      std::size_t mesh_sequence, std::size_t capacity, std::size_t maximum_beams)
        : backend_(backend), mesh_sequence_(mesh_sequence), capacity_(capacity), maximum_beams_(maximum_beams),
          embedding_(required(weights, "llm.tok.w")), final_norm_(required(weights, "llm.norm.w")),
          output_(required(weights, "llm.out.w")), step_allocator_(make_allocator()),
          copy_allocator_(make_allocator()) {
        if (mesh_sequence_ == 0U || capacity_ > 3192U || maximum_beams_ == 0U || maximum_beams_ > 32U)
            throw std::invalid_argument("invalid TokenRig KV cache shape");
        for (std::size_t layer = 0; layer < layer_count; ++layer) {
            const auto get = [&](const char * suffix) {
                return required(weights, "llm.l." + std::to_string(layer) + "." + suffix);
            };
            layers_[layer] = {get("an.w"), get("attn.q.w"), get("attn.k.w"), get("attn.v.w"), get("attn.q_norm.w"),
                get("attn.k_norm.w"), get("attn.o.w"), get("fn.w"), get("mlp.g.w"), get("mlp.u.w"), get("mlp.d.w")};
        }
    }

    // A copy between slots may still be running, and it reads the caches.
    ~qwen_kv_generator() { ggml_backend_synchronize(backend_); }

    [[nodiscard]] result<std::vector<float>> prefill(
        std::span<const float> mesh_embeddings, std::span<const std::int32_t> tokens) {
        const std::size_t sequence = mesh_sequence_ + tokens.size();
        if (mesh_embeddings.size() != mesh_sequence_ * static_cast<std::size_t>(hidden) ||
            tokens.empty() || sequence > capacity_)
            return std::unexpected(fail(error_code::invalid_argument, "invalid TokenRig KV prefill input"));
        shared_ = make_cache(sequence, 1U);
        return evaluate(make_allocator().get(), mesh_embeddings, tokens, 0U);
    }

    // The beams hold the first slots, one each.
    [[nodiscard]] result<std::vector<float>> decode(
        std::span<const std::int32_t> tokens, std::span<const std::size_t> slots, std::size_t past) {
        if (tokens.empty() || slots.size() != tokens.size() || tokens.size() > maximum_beams_ ||
            past < shared_.positions || past >= capacity_ || std::ranges::max(slots) >= tokens.size())
            return std::unexpected(fail(error_code::invalid_argument, "invalid TokenRig KV decode input"));
        if (past - shared_.positions >= own_.positions) grow(past - shared_.positions + 1U);
        std::vector<std::int32_t> by_slot(tokens.size());
        for (std::size_t beam = 0; beam < slots.size(); ++beam) by_slot[slots[beam]] = tokens[beam];
        const auto logits = evaluate(step_allocator_.get(), {}, by_slot, past);
        std::vector<float> output;
        output.reserve(logits.size());
        const std::size_t width = logits.size() / slots.size();
        for (const auto slot : slots)
            output.insert(output.end(), logits.data() + slot * width, logits.data() + (slot + 1U) * width);
        return output;
    }

    // The children are assigned the first slots, one each. A parent's first child keeps the parent's slot
    // where that is one of them, and the parent's positions are copied to every other child's slot.
    [[nodiscard]] result<std::vector<std::size_t>> remap(
        std::span<const std::size_t> old_slots, std::span<const std::size_t> parents, std::size_t length) {
        constexpr std::size_t unassigned = std::numeric_limits<std::size_t>::max();
        std::vector<std::size_t> output(parents.size(), unassigned);
        std::vector<bool> retained(parents.size(), false);
        for (std::size_t child = 0; child < parents.size(); ++child) {
            const auto slot = old_slots[parents[child]];
            if (slot >= parents.size() || retained[slot]) continue;
            output[child] = slot;
            retained[slot] = true;
        }
        const std::size_t written = length - shared_.positions;
        copy_slots([&](ggml_context * context, ggml_cgraph * graph) {
            std::size_t free_slot = 0U;
            for (std::size_t child = 0; child < parents.size(); ++child) {
                if (output[child] != unassigned) continue;
                while (retained[free_slot]) ++free_slot;
                output[child] = free_slot++;
                if (written != 0U)
                    copy(context, graph, view(context, own_, 0U, written, old_slots[parents[child]], 1),
                        view(context, own_, 0U, written, output[child], 1));
            }
        });
        return output;
    }

private:
    static context_ptr make_context() {
        context_ptr context{ggml_init({128ULL << 20U, nullptr, true}), ggml_free};
        if (!context) throw std::runtime_error("cannot create TokenRig graph context");
        return context;
    }

    allocator_ptr make_allocator() const {
        return {ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)), ggml_gallocr_free};
    }

    cache make_cache(std::size_t positions, std::size_t slots) const {
        cache output{positions, make_context()};
        const auto make = [&](std::int64_t row, std::int64_t rows) {
            return ggml_new_tensor_4d(output.context.get(), GGML_TYPE_F32, row, rows, kv_heads * layer_count,
                static_cast<std::int64_t>(slots));
        };
        const auto length = static_cast<std::int64_t>(positions);
        output.all = {make(head_dim, length), make(length, head_dim)};
        output.buffer.reset(ggml_backend_alloc_ctx_tensors(output.context.get(), backend_));
        if (!output.buffer) throw std::runtime_error("cannot allocate TokenRig KV cache");
        return output;
    }

    // `length` positions from `position` on, in `slots` slots from `slot` on, of `layers` layers from `layer` on
    static key_values view(ggml_context * context, const cache & from, std::size_t position, std::size_t length,
                           std::size_t slot, std::int64_t slots, std::size_t layer = 0U,
                           std::size_t layers = layer_count) {
        const auto part = [&](ggml_tensor * tensor, std::int64_t row, std::int64_t rows, std::size_t stride) {
            return ggml_view_4d(context, tensor, row, rows, static_cast<std::int64_t>(layers * kv_heads), slots,
                tensor->nb[1], tensor->nb[2], tensor->nb[3],
                slot * tensor->nb[3] + layer * kv_heads * tensor->nb[2] + position * stride);
        };
        const auto [keys, values] = from.all;
        const auto count = static_cast<std::int64_t>(length);
        return {part(keys, head_dim, count, keys->nb[1]), part(values, count, head_dim, values->nb[0])};
    }

    static void copy(ggml_context * context, ggml_cgraph * graph, key_values from, key_values to) {
        ggml_build_forward_expand(graph, ggml_cpy(context, from.keys, to.keys));
        ggml_build_forward_expand(graph, ggml_cpy(context, from.values, to.values));
    }

    // Leaves the copies that `build` adds running: the next step's graph follows them on the backend's queue.
    template <typename Build>
    void copy_slots(const Build & build) {
        const auto context = make_context();
        auto * graph = ggml_new_graph(context.get());
        build(context.get(), graph);
        if (ggml_graph_n_nodes(graph) != 0 && (!ggml_gallocr_alloc_graph(copy_allocator_.get(), graph) ||
                ggml_backend_graph_compute_async(backend_, graph) != GGML_STATUS_SUCCESS))
            throw std::runtime_error("cannot copy TokenRig beam caches");
    }

    // Makes room for `needed` positions a slot, and reserves the memory of the largest step that fits, so that no
    // step allocates.
    void grow(std::size_t needed) {
        const auto slots = static_cast<std::int64_t>(maximum_beams_);
        auto grown = make_cache(std::min(capacity_ - shared_.positions,
            std::max<std::size_t>({needed, 2U * own_.positions, 128U})), maximum_beams_);
        if (own_.positions != 0U)
            copy_slots([&](ggml_context * context, ggml_cgraph * graph) {
                copy(context, graph, view(context, own_, 0U, own_.positions, 0U, slots),
                    view(context, grown, 0U, own_.positions, 0U, slots));
            });
        ggml_backend_synchronize(backend_);
        own_ = std::move(grown);
        const auto context = make_context();
        const auto largest = build_step(context.get(), maximum_beams_, own_.positions - 1U, false);
        if (!ggml_gallocr_reserve(step_allocator_.get(), largest.graph))
            throw std::runtime_error("cannot reserve TokenRig KV decode graph");
    }

    // The prefill evaluates the mesh and one beam's tokens, and writes the shared positions. A step evaluates a
    // token of each beam, and writes the beams' own position `own`.
    step_graph build_step(ggml_context * context, std::size_t tokens, std::size_t own, bool prefill) const {
        const auto count = static_cast<std::int64_t>(tokens);
        const auto length = prefill ? static_cast<std::int64_t>(shared_.positions) : 1;
        const auto batch = prefill ? 1 : count;
        step_graph step{};
        step.graph = ggml_new_graph_custom(context, 8192, false);
        step.ids = ggml_new_tensor_1d(context, GGML_TYPE_I32, count);
        step.positions = ggml_new_tensor_1d(context, GGML_TYPE_I32, length);
        ggml_set_input(step.ids);
        ggml_set_input(step.positions);
        auto * state = ggml_get_rows(context, embedding_, step.ids);
        if (prefill) {
            step.mesh = ggml_new_tensor_2d(context, GGML_TYPE_F32, hidden, static_cast<std::int64_t>(mesh_sequence_));
            ggml_set_input(step.mesh);
            step.mask = causal_mask(context, length);
            state = ggml_concat(context, step.mesh, state, 1);
        }
        for (std::size_t layer = 0; layer < layer_count; ++layer) {
            const auto & weights = layers_[layer];
            auto * normalized = rms(context, state, weights.attention_norm, 1e-6F);
            const auto project = [&](ggml_tensor * weight, std::int64_t parts) {
                return ggml_reshape_4d(context, linear(context, normalized, weight), head_dim, parts, length, batch);
            };
            const auto rotated = [&](ggml_tensor * input, ggml_tensor * norm) {
                input = ggml_rope_ext(context, rms(context, input, norm, 1e-6F), step.positions, nullptr, head_dim,
                    GGML_ROPE_TYPE_NEOX, 3192, 1'000'000.0F, 1.0F, 0.0F, 1.0F, 0.0F, 0.0F);
                return ggml_permute(context, input, 0, 2, 1, 3);
            };
            auto * q = rotated(project(weights.q, heads), weights.q_norm);
            auto * k = rotated(project(weights.k, kv_heads), weights.k_norm);
            auto * v = ggml_permute(context, project(weights.v, kv_heads), 1, 2, 0, 3);
            const auto shared = view(context, shared_, 0U, shared_.positions, 0U, 1, layer, 1U);
            // The writes enter the graph here, ahead of the products that read them.
            copy(context, step.graph, {k, v}, prefill ? shared : view(context, own_, own, 1U, 0U, batch, layer, 1U));
            // Every beam's query is multiplied with the shared keys, and with the beam's own keys. A product with
            // sixteen heads of queries reads each of the eight heads of keys twice.
            key_values written{};
            auto * scores = linear(context, q, shared.keys);
            if (!prefill) {
                written = view(context, own_, 0U, own + 1U, 0U, batch, layer, 1U);
                scores = ggml_concat(context, scores, linear(context, q, written.keys), 0);
            }
            auto * attention = ggml_soft_max_ext(context, scores, step.mask,
                1.0F / std::sqrt(static_cast<float>(head_dim)), 0.0F);
            const auto attend = [&](ggml_tensor * values, std::size_t position) {
                return linear(context, ggml_view_4d(context, attention, values->ne[0], length, heads, batch,
                    attention->nb[1], attention->nb[2], attention->nb[3], position * attention->nb[0]), values);
            };
            auto * attended = attend(shared.values, 0U);
            if (prefill) attended = ggml_cont(context, ggml_permute(context, attended, 0, 2, 1, 3));
            else attended = ggml_add(context, attended, attend(written.values, shared_.positions));
            state = ggml_add(context, state, linear(context,
                ggml_reshape_2d(context, attended, heads * head_dim, length * batch), weights.o));
            normalized = rms(context, state, weights.feed_norm, 1e-6F);
            auto * gate = linear(context, normalized, weights.gate);
            auto * up = linear(context, normalized, weights.up);
            auto * gated = prefill ? ggml_mul(context, ggml_silu(context, gate), up) :
                ggml_swiglu_split(context, gate, up);
            state = ggml_add(context, state, linear(context, gated, weights.down));
        }
        state = rms(context, state, final_norm_, 1e-6F);
        step.logits = linear(context, ggml_view_2d(context, state, hidden, batch, state->nb[1],
            static_cast<std::size_t>(length - 1) * state->nb[1]), output_);
        ggml_build_forward_expand(step.graph, step.logits);
        return step;
    }

    std::vector<float> evaluate(ggml_gallocr * allocator, std::span<const float> mesh,
                                std::span<const std::int32_t> tokens, std::size_t position) const {
        const auto context = make_context();
        const auto step = build_step(context.get(), tokens.size(), position - shared_.positions, !mesh.empty());
        if (!ggml_gallocr_alloc_graph(allocator, step.graph))
            throw std::runtime_error("cannot allocate TokenRig KV graph");
        std::vector<std::int32_t> positions(static_cast<std::size_t>(ggml_nelements(step.positions)));
        std::iota(positions.begin(), positions.end(), static_cast<std::int32_t>(position));
        ggml_backend_tensor_set(step.ids, tokens.data(), 0, tokens.size_bytes());
        ggml_backend_tensor_set(step.positions, positions.data(), 0, ggml_nbytes(step.positions));
        if (!mesh.empty()) {
            ggml_backend_tensor_set(step.mesh, mesh.data(), 0, mesh.size_bytes());
            ggml_backend_tensor_set(step.mask, causal_mask_values(positions.size()).data(), 0, ggml_nbytes(step.mask));
        }
        if (ggml_backend_graph_compute(backend_, step.graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("TokenRig KV graph execution failed");
        return read_f32(step.logits);
    }

    ggml_backend_t backend_;
    std::size_t mesh_sequence_, capacity_, maximum_beams_;
    ggml_tensor * embedding_, * final_norm_, * output_;
    std::array<layer_weights, layer_count> layers_{};
    allocator_ptr step_allocator_, copy_allocator_;
    // The prefill's positions, which every beam reads, and the positions each slot wrote itself
    cache shared_, own_;
};

} // namespace

"""

# The skin decoder. Decode the joints' codes together, and compute a chunk of points' queries once for all the
# joints. The port ran every joint by itself.
DECODER = """\
    using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free};
    // The ten self-attention blocks depend only on a joint's four codes and the compact condition latent.
    // Their output for every joint is kept on the backend, and each chunk of points queries it.
    const context_ptr kept{ggml_init({1ULL << 20U, nullptr, true}), ggml_free};
    auto * caches = ggml_new_tensor_3d(kept.get(), GGML_TYPE_F32, width, sequence, joints);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{
        ggml_backend_alloc_ctx_tensors(kept.get(), backend), ggml_backend_buffer_free};
    if (!buffer) return std::unexpected(fail(error_code::allocation, "cannot allocate SkinVAE cache"));
    using tensor_values = std::pair<ggml_tensor *, const float *>;
    const auto evaluate = [&](ggml_cgraph * graph, std::initializer_list<tensor_values> inputs) {
        if (!ggml_gallocr_alloc_graph(allocator.get(), graph))
            throw std::runtime_error("cannot allocate SkinVAE decoder graph");
        for (const auto & [tensor, values] : inputs) ggml_backend_tensor_set(tensor, values, 0, ggml_nbytes(tensor));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("SkinVAE decoder graph execution failed");
    };
    constexpr std::int64_t joint_group = 16;
    for (std::int64_t begin = 0; begin < joints; begin += joint_group) {
        const auto group = std::min(joint_group, joints - begin);
        const context_ptr owner{ggml_init({64ULL << 20U, nullptr, true}), ggml_free};
        auto * context = owner.get();
        auto * code_input = ggml_new_tensor_3d(context, GGML_TYPE_F32, 5, skin_tokens, group);
        auto * cond_input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 512, cond_count);
        ggml_set_input(code_input); ggml_set_input(cond_input);
        auto * state = linear(context, ggml_concat(context, linear(context, code_input, weights, "vae.FSQ.project_out"),
            ggml_repeat_4d(context, cond_input, 512, cond_count, group, 1), 1), weights, "vae.post_quant");
        for (std::size_t layer = 0; layer < 10U; ++layer)
            state = self_block(context, state, weights, "vae.decoder.blocks." + std::to_string(layer), sequence);
        auto * graph = ggml_new_graph(context);
        ggml_build_forward_expand(graph, ggml_cpy(context, state, ggml_view_3d(context, caches, width, sequence, group,
            caches->nb[1], caches->nb[2], static_cast<std::size_t>(begin) * caches->nb[2])));
        evaluate(graph, {{code_input, fsq.data() + begin * skin_tokens * 5}, {cond_input, condition_latents.data()}});
    }

    // Every point in one graph would need too much memory.
    constexpr std::size_t point_chunk = 16384U;
    const std::string stem = "vae.decoder.blocks.10";
    std::vector<std::vector<float>> result(codes.size() / 4U, std::vector<float>(points.size()));
    for (std::size_t begin = 0; begin < points.size(); begin += point_chunk) {
        const std::size_t size = std::min(point_chunk, points.size() - begin);
        const auto queries = static_cast<std::int64_t>(size);
        const auto embedding = embed_condition(points.subspan(begin, size), normals.subspan(begin, size));
        const context_ptr owner{ggml_init({64ULL << 20U, nullptr, true}), ggml_free};
        auto * context = owner.get();
        auto * query_input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 54, queries);
        ggml_set_input(query_input);
        auto * query = linear(context, query_input, weights, "vae.decoder.proj_query");
        auto * q = ggml_reshape_3d(context, linear(context, norm(context, query, weights, stem + ".norm2"),
            weights, stem + ".attn2.to_q"), head_dim, heads, queries);
        auto * graph = ggml_new_graph_custom(context, static_cast<std::size_t>(joints) * 64U + 64U, false);
        std::vector<ggml_tensor *> outputs;
        for (std::size_t joint = 0; joint < result.size(); ++joint) {
            auto * data = norm(context, ggml_view_2d(context, caches, width, sequence, caches->nb[1],
                joint * caches->nb[2]), weights, stem + ".attn2.norm_cross");
            const auto [k, v] = split_cross(context, linear(context, data, weights, stem + ".attn2.to_k"),
                linear(context, data, weights, stem + ".attn2.to_v"), sequence);
            auto * state = ggml_add(context, query, linear(context,
                attend(context, q, k, v, queries, sequence), weights, stem + ".attn2.to_out.0"));
            state = ggml_add(context, state, feed_forward(context,
                norm(context, state, weights, stem + ".norm3"), weights, stem + ".ff"));
            outputs.push_back(ggml_sigmoid(context, linear(context,
                norm(context, state, weights, "vae.decoder.norm_out"), weights, "vae.decoder.proj_out")));
            ggml_set_output(outputs.back());
            ggml_build_forward_expand(graph, outputs.back());
        }
        evaluate(graph, {{query_input, embedding.data()}});
        for (std::size_t joint = 0; joint < outputs.size(); ++joint)
            ggml_backend_tensor_get(outputs[joint], result[joint].data() + begin, 0, ggml_nbytes(outputs[joint]));
    }
"""

EDITS = {
    "src/qwen.cpp": (
        ("#include <memory>\n", "#include <memory>\n#include <numeric>\n"),
        ("#include <algorithm>\n", "#include <dispatch/dispatch.h>\n\n#include <algorithm>\n#include <array>\n"),
        ("ggml_repeat(context, weight, normalized)", "weight"),
        # A run is timed as a whole: the port timed the parts of each step.
        (
            ("using profile_clock = ", "    qwen_profile_stats * previous_;\n};\n"),
            "using qwen_profile_session = profile_scope;\n",
        ),
        # Choose the beams' candidates on several threads, with no search of the earlier tokens for each code.
        (
            ("std::vector<std::pair<double, std::int32_t>> beam_candidates(\n", "    return candidates;\n}\n"),
            """\
// `find(beam)` of each beam, called on several threads
template <typename Find>
auto beam_candidates(std::size_t count, const Find & find) {
    std::vector<std::vector<std::pair<double, std::int32_t>>> found(count);
    auto * output = found.data();
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(std::size_t beam) { output[beam] = find(beam); });
    return found;
}
""",
        ),
        (
            ("    candidates.reserve(", ");\n"),
            """\
    candidates.reserve(logits.size());
    std::vector<bool> repeated(logits.size());
    for (const auto token : previous) repeated[static_cast<std::size_t>(token)] = true;
""",
            2,
        ),
        (
            "std::find(previous.begin(), previous.end(), token) != previous.end()",
            "repeated[static_cast<std::size_t>(token)]",
            2,
        ),
        (
            "        std::vector<beam_state> beams(1U);\n",
            """\
        std::vector<beam_state> beams(1U);
        std::vector<std::int32_t> codes(32768U);
        std::iota(codes.begin(), codes.end(), 267);
""",
        ),
        (
            "            for (std::size_t beam = 0; beam < beams.size(); ++beam) {\n",
            """\
            const auto found = beam_candidates(beams.size(), [&](std::size_t beam) {
                return masked_candidates({current_logits->data() + beam * vocabulary, vocabulary}, codes,
                    beams[beam].tokens, options);
            });
            for (std::size_t beam = 0; beam < beams.size(); ++beam) {
""",
        ),
        (
            ("                const std::span<const float> beam_logits{\n", ", beams[beam].tokens, options))\n"),
            "                for (const auto & [score, token] : found[beam])\n",
        ),
        (
            "        for (std::size_t index = 0; index < valid_beams.size(); ++index) {\n",
            """\
        const auto found = beam_candidates(valid_beams.size(), [&](std::size_t index) {
            const auto beam = valid_beams[index];
            return masked_candidates({current_logits->data() + beam * vocabulary, vocabulary}, allowed_by_beam[index],
                active[beam].tokens, options);
        });
        for (std::size_t index = 0; index < valid_beams.size(); ++index) {
""",
        ),
        (
            ("            const std::span<const float> beam_logits{\n", ", active[beam].tokens, options))\n"),
            "            for (const auto & [score, token] : found[index])\n",
        ),
        # The other evaluators serve the port's own tools, which are not built.
        (("ggml_tensor * repeat_kv(", "\n}\n\nstd::vector<float> read_f32("), "std::vector<float> read_f32("),
        (
            ("class qwen_graph_evaluator {\n", "result<std::vector<std::int32_t>> generate_skin_codes("),
            GENERATOR + "result<std::vector<std::int32_t>> generate_skin_codes(",
        ),
    ),
    # ggml's Metal kernel for a product with a few columns takes up to eight; a step has one column per beam, and
    # there are ten beams.
    "ggml/src/ggml-metal/ggml-metal-ops.cpp": (
        ("(ne11 >= 2 && ne11 <= 8)", "(ne11 >= 2 && ne11 <= 10)"),
        ("            case 6:\n", "            case 6:\n            case 9:\n"),
        ("            case 5:\n", "            case 5:\n            case 10:\n"),
    ),
    "src/skin_vae.cpp": (
        ("ggml_repeat(context, bias, output)", "bias"),
        ('ggml_repeat(context, need(weights, stem + ".w"), output)', 'need(weights, stem + ".w")'),
        ('ggml_repeat(context, need(weights, stem + ".b"), output)', 'need(weights, stem + ".b")'),
        (
            ("ggml_reshape_3d(context, ggml_cont(context, joined), head_dim * 3, ", "joined->nb[1], joined->nb[2],"),
            """\
ggml_reshape_4d(context, joined, head_dim * 3, heads, sequence, joined->ne[2]);
    const auto part = [&](std::size_t index) {
        return ggml_view_4d(context, joined, head_dim, heads, sequence, joined->ne[3],
            joined->nb[1], joined->nb[2], joined->nb[3],""",
        ),
        (
            ("ggml_soft_max(context,\n", "std::sqrt(static_cast<float>(head_dim))));\n"),
            """\
ggml_soft_max_ext(context, scores, nullptr,
        1.0F / std::sqrt(static_cast<float>(head_dim)), 0.0F);
""",
        ),
        (
            "ggml_reshape_2d(context, output, width, query_count)",
            "ggml_reshape_3d(context, output, width, query_count, output->ne[3])",
        ),
        (
            "result<std::vector<float>> decode_skin_joint(",
            """\
// Each joint's weight at each point. `codes` holds four per joint.
result<std::vector<std::vector<float>>> decode_skin_joints(""",
        ),
        ("codes.size() != 4U ||", "codes.empty() || codes.size() % 4U != 0U ||"),
        (
            "    std::vector<float> fsq(20U);\n",
            """\
    const auto joints = static_cast<std::int64_t>(codes.size() / 4U);
    std::vector<float> fsq(codes.size() * 5U);
""",
        ),
        (
            (
                "    // The ten self-attention blocks depend only on the four codes",
                "result.begin() + static_cast<std::ptrdiff_t>(begin));\n    }\n",
            ),
            DECODER,
        ),
    ),
    "src/internal.hpp": (
        ("#include <cstdint>\n", '#include "mapped_gguf.hpp"\n\n#include <cstdint>\n'),
        ("    ggml_backend_buffer_t buffer = nullptr;\n", "    mapped_gguf mapped;\n"),
        (
            "result<std::vector<float>> decode_skin_joint(",
            "result<std::vector<std::vector<float>>> decode_skin_joints(",
        ),
    ),
    # Find the sampled points that a vertex reads before the decoder runs, and decode only those.
    "src/binding.hpp": (
        (
            "struct precise_vec3 { double x, y, z; };\n",
            """\
struct precise_vec3 { double x, y, z; };

// Each vertex's eight nearest sampled points, nearest first, as squared distance and index.
using sample_neighbors = std::vector<std::vector<std::pair<float, std::uint32_t>>>;
sample_neighbors nearest_samples(std::span<const vec3> normalized_vertices, std::span<const vec3> sampled_points);
""",
        ),
        ("std::span<const vec3> sampled_points,\n", "const sample_neighbors & found,\n", 3),
    ),
    "src/binding.cpp": (
        ("std::span<const vec3> sampled_points,\n", "const sample_neighbors & found,\n", 4),
        ("sampled_points, dense_joint_weights", "found, dense_joint_weights", 3),
        (("    std::vector<dvec3> sampled_double;\n", "tree{std::move(sampled_double)};\n"), ""),
        (
            ("        const auto point = normalized_vertices[vertex];\n        const auto neighbors", "8U);\n"),
            "        const auto & neighbors = found[vertex];\n",
        ),
        (
            "skin integrate_learned_binding(\n",
            """\
sample_neighbors nearest_samples(std::span<const vec3> normalized_vertices, std::span<const vec3> sampled_points) {
    std::vector<dvec3> sampled_double;
    sampled_double.reserve(sampled_points.size());
    for (const auto value : sampled_points) sampled_double.push_back({value.x, value.y, value.z});
    const scipy_point_tree tree{std::move(sampled_double)};
    sample_neighbors found;
    found.reserve(normalized_vertices.size());
    for (const auto point : normalized_vertices) found.push_back(tree.nearest({point.x, point.y, point.z}, 8U));
    return found;
}

skin integrate_learned_binding(
""",
        ),
    ),
    "src/model.cpp": (
        (
            ("    std::vector<std::vector<float>> dense(", " = std::move(*decoded);\n        }\n    }\n"),
            """\
    auto found = detail::nearest_samples(normalized_vertices, sampled_points);
    std::vector<vec3> points, normals;
    std::vector<std::uint32_t> places(sampled_points.size());
    for (const auto & neighbors : found)
        for (const auto & [distance, index] : neighbors) places[index] = 1U;
    for (std::size_t index = 0; index < places.size(); ++index) {
        if (places[index] == 0U) continue;
        places[index] = static_cast<std::uint32_t>(points.size());
        points.push_back(sampled_points[index]);
        normals.push_back(sampled_normals[index]);
    }
    for (auto & neighbors : found)
        for (auto & [distance, index] : neighbors) index = places[index];
    const auto decoded = detail::profiled("binding.decode.skin_vae", [&] {
        return detail::decode_skin_joints(weights, backend, codes, vae_condition, points, normals);
    });
    if (!decoded) return std::unexpected(decoded.error());
    const auto & dense = *decoded;
""",
        ),
        ("sampled_points, dense,", "found, dense,", 2),
    ),
    # Map a weight file. The port read it into memory of its own.
    "src/weights.cpp": (
        ("    if (buffer != nullptr) ggml_backend_buffer_free(buffer);\n", ""),
        (("    output->buffer = ggml_backend_alloc_ctx_tensors(", "    std::vector<char> scratch(8U << 20U);\n"), ""),
        (
            ("        const std::size_t bytes = ", "            done += amount;\n        }\n    }\n"),
            """\
    }
    if (const char * error = output->mapped.place(path, output->file, output->context, backend))
        return std::unexpected(fail(error_code::io, error + (": " + path.string())));
""",
        ),
    ),
}


def main() -> None:
    weights = {f"{name}.gguf": f"F16/{name}.gguf" for name in ("mesh-encoder", "skin-vae", "tokenrig")}
    pinned.port(HERE, "skin-tokens.cpp", EDITS, OPTIONS, "mesh2rig.skintokens", ("LICENSE",), weights)


if __name__ == "__main__":
    main()
