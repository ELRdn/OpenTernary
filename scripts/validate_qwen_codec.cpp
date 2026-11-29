#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

// Decode Python's exhaustive packed corpus, then exercise the registered CPU dot.
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    FILE * in = fopen(argv[1], "rb");
    FILE * out = fopen(argv[2], "wb");
    if (!in || !out) return 2;
    ggml_init_params params = { 16384, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return 2;
    unsigned char block[56];
    float decoded[256];
    std::vector<float> activation(256);
    for (int j = 0; j < 256; ++j) activation[j] = std::sin(float(j));
    const auto * traits = ggml_get_type_traits(GGML_TYPE_OT_TQ1_G128);
    const auto * cpu = ggml_get_type_traits_cpu(GGML_TYPE_OT_TQ1_G128);
    size_t blocks = 0;
    size_t bytes;
    while ((bytes = fread(block, 1, 56, in)) != 0) {
        if (bytes != 56 || !ggml_validate_row_data(GGML_TYPE_OT_TQ1_G128, block, 56)) return 3;
        traits->to_float(block, decoded, 256);
        if (fwrite(decoded, sizeof(float), 256, out) != 256) return 4;
        float actual = 0, expected = 0;
        cpu->vec_dot(256, &actual, 0, block, 0, activation.data(), 0, 1);
        for (int j = 0; j < 256; ++j) expected += decoded[j]*activation[j];
        if (!std::isfinite(actual) || std::fabs(actual-expected) > 1e-5f) {
            fprintf(stderr, "dot mismatch actual=%.9g expected=%.9g\n", actual, expected);
            return 5;
        }
        ++blocks;
    }
    fclose(in);
    fclose(out);
    ggml_free(ctx);
    printf("PASS: %zu blocks, registered decoder and CPU dot\n", blocks);
    return blocks ? 0 : 6;
}
