#pragma once
#include "safetensors.h"
#include <array>

namespace glimmer {
constexpr unsigned layer_count = 52, hidden = 6656, intermediate = 19968;
constexpr unsigned head_dim = 128, q_heads = 32, kv_heads = 2;
constexpr unsigned q_width = q_heads * head_dim, kv_width = kv_heads * head_dim;
constexpr unsigned vocab = 202048, chunk_size = 32;
constexpr std::array<unsigned, 8> golden_layers{0, 1, 3, 13, 25, 37, 49, 51};
constexpr std::array<unsigned, 5> tap_layers{1, 13, 25, 37, 49};

enum Projection { Q, K, V, AttnGate, O, Gate, Up, Down, ProjectionCount };
enum Norm { PreAttn, PostAttn, PreFFN, PostFFN, NormCount };
struct PackedWeight {
    unsigned n, k;
    std::array<const Tensor*, 3> tensors; // packed, scale, offset
};
struct Layer {
    bool is_swa;
    double rope_theta;
    std::array<PackedWeight, ProjectionCount> proj;
    std::array<const Tensor*, NormCount> norm;
};
struct Model {
    explicit Model(const std::filesystem::path& dir);
    Safetensors storage;
    std::array<Layer, layer_count> layers;
    PackedWeight embed_tokens, lm_head;
    const Tensor* norm;
    double qk_scale_factor, rms_norm_eps, post_norm_eps, output_multiplier, softcap;
    unsigned sliding_window, max_positions, eos;
};
} // namespace glimmer
