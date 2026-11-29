// BOS full-document PPL (bos-ppl-v3 targets) plus full-vocabulary KL(ref || model).
//
//   score_gguf_kl MODEL.gguf IDS.txt --save REF.otlg            reference run: PPL, store logits
//   score_gguf_kl MODEL.gguf IDS.txt --ref REF.otlg [TOKENS.f32] candidate run: PPL + KL + top-1
//
// Reference logits are stored per scored position as uint16 with a per-row affine map
// (logit = lo + q * step). KL uses T=1 over the full vocabulary. GPU layers: OT_N_GPU_LAYERS.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static const char MAGIC[8] = {'O', 'T', 'L', 'G', 'T', '0', '1', '\0'};
static const int THREADS = 12;

struct RowStats {
    double nll = 0.0;
    double kl = 0.0;
    int top1 = 0;
};

static double log_sum_exp(const float * x, int n, float * max_out) {
    float m = x[0];
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::exp(double(x[i]) - m);
    *max_out = m;
    return m + std::log(s);
}

static int argmax(const float * x, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return best;
}

static void quantize_row(const float * x, int n, uint8_t * out) {
    float lo = x[0], hi = x[0];
    for (int i = 1; i < n; ++i) { lo = std::min(lo, x[i]); hi = std::max(hi, x[i]); }
    const float step = hi > lo ? (hi - lo) / 65535.0f : 1.0f;
    std::memcpy(out, &lo, 4);
    std::memcpy(out + 4, &step, 4);
    uint16_t * q = reinterpret_cast<uint16_t *>(out + 8);
    for (int i = 0; i < n; ++i) {
        const float v = std::round((x[i] - lo) / step);
        q[i] = uint16_t(std::min(65535.0f, std::max(0.0f, v)));
    }
}

static void dequantize_row(const uint8_t * in, int n, float * x) {
    float lo, step;
    std::memcpy(&lo, in, 4);
    std::memcpy(&step, in + 4, 4);
    const uint16_t * q = reinterpret_cast<const uint16_t *>(in + 8);
    for (int i = 0; i < n; ++i) x[i] = lo + float(q[i]) * step;
}

// KL(p_ref || p_model) with both distributions from logits.
static double kl_div(const float * ref, const float * model, int n) {
    float mr, mm;
    const double lr = log_sum_exp(ref, n, &mr);
    const double lm = log_sum_exp(model, n, &mm);
    double kl = 0.0;
    for (int i = 0; i < n; ++i) {
        const double a = double(ref[i]) - lr;
        kl += std::exp(a) * (a - (double(model[i]) - lm));
    }
    return std::max(0.0, kl);
}

int main(int argc, char ** argv) {
    try {
        if (argc < 5 || (std::strcmp(argv[3], "--save") && std::strcmp(argv[3], "--ref"))) {
            std::fprintf(stderr, "usage: score_gguf_kl MODEL IDS (--save REF | --ref REF [TOKENS.f32])\n");
            return 2;
        }
        const bool save = std::strcmp(argv[3], "--save") == 0;
        const std::string ref_path = argv[4];
        const std::string tokens_path = (!save && argc >= 6) ? argv[5] : "";

        std::vector<std::vector<llama_token>> docs;
        {
            std::ifstream input(argv[2]);
            if (!input) throw std::runtime_error("cannot open IDs");
            std::string line;
            while (std::getline(input, line)) {
                std::istringstream stream(line);
                std::vector<llama_token> ids;
                int v;
                while (stream >> v) ids.push_back(v);
                if (ids.size() < 3 || ids.size() > 512 || ids[0] != 2) throw std::runtime_error("bad sequence/BOS");
                docs.push_back(std::move(ids));
            }
        }
        int64_t n_rows = 0;
        for (auto & d : docs) n_rows += int64_t(d.size()) - 2;

        ggml_backend_load_all();
        llama_model_params mp = llama_model_default_params();
        const char * ngl = std::getenv("OT_N_GPU_LAYERS");
        mp.n_gpu_layers = ngl ? std::atoi(ngl) : 0;
        llama_model * model = llama_model_load_from_file(argv[1], mp);
        if (!model) throw std::runtime_error("cannot load model");
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int V = llama_vocab_n_tokens(vocab);
        if (llama_vocab_bos(vocab) != 2 || V != 262144) throw std::runtime_error("unexpected vocab/BOS");
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 512;
        cp.n_batch = 512;
        cp.n_ubatch = 512;
        cp.n_threads = THREADS;
        cp.n_threads_batch = THREADS;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("cannot init context");

        const size_t row_bytes = 8 + size_t(V) * 2;
        FILE * ref = std::fopen(ref_path.c_str(), save ? "wb" : "rb");
        if (!ref) throw std::runtime_error("cannot open reference file");
        int32_t n_docs = int32_t(docs.size());
        if (save) {
            std::fwrite(MAGIC, 1, 8, ref);
            std::fwrite(&V, 4, 1, ref);
            std::fwrite(&n_docs, 4, 1, ref);
            std::fwrite(&n_rows, 8, 1, ref);
            for (auto & d : docs) { int32_t t = int32_t(d.size()) - 2; std::fwrite(&t, 4, 1, ref); }
        } else {
            char magic[8];
            int32_t rv, rd;
            int64_t rr;
            if (std::fread(magic, 1, 8, ref) != 8 || std::memcmp(magic, MAGIC, 8)) throw std::runtime_error("bad magic");
            std::fread(&rv, 4, 1, ref);
            std::fread(&rd, 4, 1, ref);
            std::fread(&rr, 8, 1, ref);
            if (rv != V || rd != n_docs || rr != n_rows) throw std::runtime_error("reference shape mismatch");
            for (auto & d : docs) {
                int32_t t;
                std::fread(&t, 4, 1, ref);
                if (t != int32_t(d.size()) - 2) throw std::runtime_error("reference document length mismatch");
            }
        }
        FILE * tok = tokens_path.empty() ? nullptr : std::fopen(tokens_path.c_str(), "wb");

        std::vector<uint8_t> buffer;
        std::vector<RowStats> stats;
        std::vector<double> all_kl;
        all_kl.reserve(size_t(n_rows));
        std::vector<double> doc_nll, doc_kl;
        std::vector<int> doc_top1, doc_targets;
        double total_nll = 0.0, total_kl = 0.0;
        int64_t total_top1 = 0;

        for (size_t di = 0; di < docs.size(); ++di) {
            const auto & ids = docs[di];
            const int len = int(ids.size());
            const int rows = len - 2;
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch batch = llama_batch_init(len, 0, 1);
            batch.n_tokens = len;
            for (int i = 0; i < len; ++i) {
                batch.token[i] = ids[i];
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (i >= 1 && i < len - 1) ? 1 : 0;
            }
            if (llama_decode(ctx, batch) != 0) { llama_batch_free(batch); throw std::runtime_error("decode failed"); }

            buffer.resize(size_t(rows) * row_bytes);
            if (!save && std::fread(buffer.data(), 1, buffer.size(), ref) != buffer.size()) {
                throw std::runtime_error("reference file truncated");
            }
            stats.assign(rows, RowStats());
            std::vector<const float *> row_logits(rows);
            for (int r = 0; r < rows; ++r) {
                row_logits[r] = llama_get_logits_ith(ctx, r + 1);  // not thread-safe: resolve before workers
                if (!row_logits[r]) throw std::runtime_error("missing logits");
            }
            std::vector<std::thread> workers;
            for (int t = 0; t < THREADS; ++t) {
                workers.emplace_back([&, t]() {
                    std::vector<float> scratch(V);
                    for (int r = t; r < rows; r += THREADS) {
                        const float * logits = row_logits[r];
                        const int target = ids[r + 2];
                        float m;
                        const double lse = log_sum_exp(logits, V, &m);
                        stats[r].nll = lse - logits[target];
                        uint8_t * row = buffer.data() + size_t(r) * row_bytes;
                        if (save) {
                            quantize_row(logits, V, row);
                            dequantize_row(row, V, scratch.data());
                            stats[r].kl = kl_div(logits, scratch.data(), V);  // storage error
                            stats[r].top1 = argmax(logits, V) == argmax(scratch.data(), V);
                        } else {
                            dequantize_row(row, V, scratch.data());
                            stats[r].kl = kl_div(scratch.data(), logits, V);
                            stats[r].top1 = argmax(scratch.data(), V) == argmax(logits, V);
                        }
                    }
                });
            }
            for (auto & w : workers) w.join();
            llama_batch_free(batch);
            if (save && std::fwrite(buffer.data(), 1, buffer.size(), ref) != buffer.size()) {
                throw std::runtime_error("reference write failed");
            }
            double dn = 0.0, dk = 0.0;
            int dt = 0;
            for (int r = 0; r < rows; ++r) {
                if (!std::isfinite(stats[r].nll) || !std::isfinite(stats[r].kl)) throw std::runtime_error("nonfinite");
                dn += stats[r].nll;
                dk += stats[r].kl;
                dt += stats[r].top1;
                all_kl.push_back(stats[r].kl);
                if (tok) {
                    float rec[3] = {float(stats[r].nll), float(stats[r].kl), float(stats[r].top1)};
                    std::fwrite(rec, 4, 3, tok);
                }
            }
            doc_nll.push_back(dn);
            doc_kl.push_back(dk);
            doc_top1.push_back(dt);
            doc_targets.push_back(rows);
            total_nll += dn;
            total_kl += dk;
            total_top1 += dt;
            std::fprintf(stderr, "doc %zu/%zu rows=%d nll=%.4f kl=%.6f\n", di + 1, docs.size(), rows, dn, dk);
        }
        std::fclose(ref);
        if (tok) std::fclose(tok);

        std::vector<double> sorted = all_kl;
        std::sort(sorted.begin(), sorted.end());
        auto quantile = [&](double q) { return sorted[size_t(std::min<double>(sorted.size() - 1, std::floor(q * (sorted.size() - 1))))]; };
        std::printf("{\"status\":\"COMPLETE\",\"protocol\":\"bos-ppl-v3-full-document-raw-targets\",\"mode\":\"%s\","
                    "\"kl_definition\":\"%s\",\"document_count\":%d,\"scored_tokens\":%lld,"
                    "\"nll_sum\":%.12f,\"mean_nll\":%.12f,\"ppl\":%.12f,"
                    "\"kl_mean\":%.12g,\"kl_median\":%.12g,\"kl_p99\":%.12g,\"kl_max\":%.12g,\"top1_agreement\":%.12f,\"documents\":[",
                    save ? "save" : "compare",
                    save ? "storage error: KL(exact logits || uint16 stored logits)" : "KL(reference || model), T=1, full vocabulary",
                    n_docs, (long long)n_rows, total_nll, total_nll / n_rows, std::exp(total_nll / n_rows),
                    total_kl / n_rows, quantile(0.5), quantile(0.99), sorted.back(), double(total_top1) / n_rows);
        for (size_t i = 0; i < doc_nll.size(); ++i) {
            std::printf("%s{\"scored_tokens\":%d,\"nll_sum\":%.12f,\"kl_sum\":%.12g,\"top1\":%d}", i ? "," : "",
                        doc_targets[i], doc_nll[i], doc_kl[i], doc_top1[i]);
        }
        std::printf("]}\n");
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
