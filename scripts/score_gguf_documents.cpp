// Frozen token IDs, whole-document causal NLL; no model-specific BOS insertion.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static bool trace_tensor(ggml_tensor * tensor, bool ask, void * directory) {
    const std::string name = ggml_get_name(tensor);
    const bool selected = name == "embd" || name == "result_norm" ||
        (name.size() > 2 && name.substr(name.size()-2) == "-0");
    if (ask) return selected;
    if (!selected || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) return true;
    const std::filesystem::path root(static_cast<const char *>(directory));
    std::filesystem::create_directories(root);
    std::vector<float> data(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
    FILE * file = fopen((root/(name+".f32")).c_str(), "wb");
    if (!file || fwrite(data.data(), sizeof(float), data.size(), file) != data.size()) return false;
    fclose(file);
    return true;
}

static double nll(const float * logits, int target, int vocab) {
    if (!logits || target < 0 || target >= vocab) throw std::runtime_error("invalid logits/target");
    const double maximum = *std::max_element(logits, logits + vocab);
    double sum = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite logits");
        sum += std::exp(double(logits[i]) - maximum);
    }
    const double result = maximum + std::log(sum) - logits[target];
    if (!std::isfinite(result)) throw std::runtime_error("nonfinite NLL");
    return result;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 7) throw std::runtime_error("usage: score MODEL IDS OUTPUT VOCAB THREADS MAX_LENGTH");
        const int vocab_expected = std::stoi(argv[4]);
        const int threads = std::stoi(argv[5]);
        const int max_length = std::stoi(argv[6]);
        if (threads < 1 || max_length < 2 || vocab_expected < 1) throw std::runtime_error("invalid settings");
        std::ifstream input(argv[2]);
        if (!input) throw std::runtime_error("cannot open frozen IDs");
        ggml_backend_load_all();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(argv[1], mp);
        if (!model) throw std::runtime_error("cannot load GGUF");
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        if (vocab != vocab_expected) throw std::runtime_error("vocabulary mismatch");
        auto cp = llama_context_default_params();
        cp.n_ctx = max_length;
        cp.n_batch = max_length;
        cp.n_ubatch = max_length;
        cp.n_threads = threads;
        cp.n_threads_batch = threads;
        if (const char * trace = std::getenv("OPENTERNARY_TRACE")) {
            cp.cb_eval = trace_tensor;
            cp.cb_eval_user_data = const_cast<char *>(trace);
        }
        const bool f32_kv = std::getenv("OPENTERNARY_F32_KV") != nullptr;
        if (f32_kv) {
            cp.type_k = GGML_TYPE_F32;
            cp.type_v = GGML_TYPE_F32;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("cannot initialize context");
        std::vector<double> losses;
        std::vector<int> counts;
        std::string line;
        while (std::getline(input, line)) {
            std::istringstream stream(line);
            std::vector<llama_token> ids;
            int token;
            while (stream >> token) {
                if (token < 0 || token >= vocab) throw std::runtime_error("out-of-range token");
                ids.push_back(token);
            }
            if (!stream.eof() || ids.size() < 2 || ids.size() > size_t(max_length))
                throw std::runtime_error("invalid frozen sequence");
            llama_memory_clear(llama_get_memory(ctx), true);
            auto batch = llama_batch_init(int(ids.size()), 0, 1);
            batch.n_tokens = int(ids.size());
            for (int i = 0; i < batch.n_tokens; ++i) {
                batch.token[i] = ids[i];
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = i < batch.n_tokens - 1;
            }
            if (llama_decode(ctx, batch)) throw std::runtime_error("decode failed");
            double loss = 0;
            for (size_t i = 1; i < ids.size(); ++i)
                loss += nll(llama_get_logits_ith(ctx, int(i) - 1), ids[i], vocab);
            llama_batch_free(batch);
            losses.push_back(loss);
            counts.push_back(int(ids.size()) - 1);
            std::fprintf(stderr, "document %zu targets=%d nll=%.8f\n", losses.size(), counts.back(), loss);
        }
        double total = 0;
        long long targets = 0;
        for (size_t i = 0; i < losses.size(); ++i) { total += losses[i]; targets += counts[i]; }
        if (!targets) throw std::runtime_error("no targets");
        FILE * out = std::fopen(argv[3], "w");
        if (!out) throw std::runtime_error("cannot open output");
        std::fprintf(out, "{\"status\":\"COMPLETE\",\"protocol\":\"%s\",\"document_count\":%zu,"
                     "\"scored_tokens\":%lld,\"nll_sum\":%.12f,\"mean_nll\":%.12f,\"ppl\":%.12f,\"documents\":[",
                     f32_kv ? "qwen-full-document-f32-kv-v1" : "qwen-full-document-v1",
                     losses.size(), targets, total, total / targets, std::exp(total / targets));
        for (size_t i = 0; i < losses.size(); ++i)
            std::fprintf(out, "%s{\"scored_tokens\":%d,\"nll_sum\":%.12f}", i ? "," : "", counts[i], losses[i]);
        std::fprintf(out, "]}\n");
        if (std::fclose(out)) throw std::runtime_error("output write failed");
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
}
