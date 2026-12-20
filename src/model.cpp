#include "model.h"
#include "json_mini.h"
#include <fstream>
#include <iterator>
#include <cmath>

namespace glimmer {
namespace {
constexpr const char* text = "model.language_model.";
constexpr const char* norms[] = {"input_layernorm", "post_attention_layernorm",
                                 "pre_feedforward_layernorm", "post_feedforward_layernorm"};
constexpr const char* projs[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
                                 "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
constexpr unsigned ns[] = {q_width, kv_width, kv_width, q_width, hidden, intermediate, intermediate, hidden};
constexpr unsigned ks[] = {hidden, hidden, hidden, hidden, q_width, hidden, hidden, intermediate};
constexpr const char* suffix[] = {".weight_packed", ".weight_scale", ".weight_offset"};
std::string prefix(unsigned i) { return std::string(text) + "layers." + std::to_string(i) + "."; }
}
Model::Model(const std::filesystem::path& dir) {
    std::ifstream f(dir / "config.json");
    if (!f) throw std::runtime_error("cannot read " + (dir / "config.json").string());
    const std::string raw((std::istreambuf_iterator<char>(f)), {});
    const auto doc = jm::parse(raw);
    const auto& c = doc.get("text_config");
    const auto expect = [&](const char* key, unsigned value) {
        if (!c.get(key).is_int() || c.get(key).as_int() != value)
            throw std::runtime_error(std::string("unsupported model geometry: ") + key);
    };
    expect("num_hidden_layers", layer_count); expect("hidden_size", hidden);
    expect("intermediate_size", intermediate); expect("vocab_size", vocab);
    expect("head_dim", head_dim); expect("num_attention_heads", q_heads);
    expect("num_key_value_heads", kv_heads); expect("sliding_window", 2048);
    if (c.get("model_type").as_str() != "muse_glimmer_text" || c.get("attention_bias").as_bool() ||
        c.get("tie_word_embeddings").as_bool() || c.get("hidden_activation").as_str() != "silu")
        throw std::runtime_error("unsupported text model graph");
    const auto number = [&](const char* key) {
        const double v = c.get(key).as_double();
        if (!(v > 0) || !std::isfinite(v) || !std::isfinite(float(v)))
            throw std::runtime_error(std::string("invalid model parameter: ") + key);
        return v;
    };
    qk_scale_factor = number("qk_scale_factor"); rms_norm_eps = number("rms_norm_eps");
    post_norm_eps = number("post_norm_eps"); output_multiplier = number("output_multiplier");
    softcap = number("final_logit_softcapping"); sliding_window = 2048;
    const auto positions = c.get("max_position_embeddings").as_int(), eos_id = c.get("eos_token_id").as_int();
    if (positions < sliding_window || positions > 1048576 || eos_id < 0 || eos_id >= vocab)
        throw std::runtime_error("invalid context limit or EOS ID");
    max_positions = unsigned(positions); eos = unsigned(eos_id);
    const auto& kinds = c.get("layer_types"); const auto& theta = c.get("layer_rope_theta");
    if (kinds.size() != layer_count || theta.size() != layer_count)
        throw std::runtime_error("missing per-layer attention configuration");
    std::vector<std::string> names;
    const auto add = [&](const std::string& base) { for (auto s : suffix) names.push_back(base + s); };
    add(std::string(text) + "embed_tokens"); add("lm_head");
    names.push_back(std::string(text) + "norm.weight");
    for (unsigned i = 0; i < layer_count; ++i) {
        auto& l = layers[i];
        l.is_swa = kinds.at(i).as_str() == "sliding_attention";
        l.rope_theta = theta.at(i).as_double();
        if (l.is_swa != (i % 4 != 3) || (!l.is_swa && kinds.at(i).as_str() != "full_attention") ||
            l.rope_theta != (l.is_swa ? 500000.0 : 0.0))
            throw std::runtime_error("unexpected attention configuration at layer " + std::to_string(i));
        for (auto p : projs) add(prefix(i) + p);
        for (auto n : norms) names.push_back(prefix(i) + n + ".weight");
    }
    storage.open(dir, names);
    const auto tensor = [&](const std::string& key, const char* dtype, std::vector<int64_t> shape, size_t bytes) {
        const auto& t = storage.at(key);
        if (t.dtype != dtype || t.shape != shape || t.bytes != bytes)
            throw std::runtime_error("unexpected tensor layout: " + key);
        return &t;
    };
    const auto packed = [&](const std::string& name, unsigned n, unsigned k) -> PackedWeight {
        return {n, k, {tensor(name + suffix[0], "U8", {n, k/2}, size_t(n)*k/2),
                       tensor(name + suffix[1], "F16", {n, k/256}, size_t(n)*k/128),
                       tensor(name + suffix[2], "F16", {n, k/256}, size_t(n)*k/128)}};
    };
    const auto weight = [&](const std::string& name) { return tensor(name + ".weight", "BF16", {hidden}, hidden*2); };
    embed_tokens = packed(std::string(text) + "embed_tokens", vocab, hidden);
    lm_head = packed("lm_head", vocab, hidden);
    norm = weight(std::string(text) + "norm");
    for (unsigned i = 0; i < layer_count; ++i) {
        for (unsigned p = 0; p < ProjectionCount; ++p) layers[i].proj[p] = packed(prefix(i) + projs[p], ns[p], ks[p]);
        for (unsigned n = 0; n < NormCount; ++n) layers[i].norm[n] = weight(prefix(i) + norms[n]);
    }
}
} // namespace glimmer
