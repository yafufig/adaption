// Emit one token count and one last-token vector per stdin line from a local GGUF.
// Binary stdout contains int32 dimension followed by (int32 count, float32[dimension]) records.
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include "llama.h"
#include "ggml-backend.h"

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t offload_devices[] = {nullptr};
    mp.devices = offload_devices;
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    cp.op_offload = cp.offload_kqv = false;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    const int32_t dimension = llama_model_n_embd_out(model);
    std::fwrite(&dimension, sizeof(dimension), 1, stdout);
    const auto vocab = llama_model_get_vocab(model);
    std::vector<llama_token> ids(cp.n_ctx);
    std::string text;
    while (std::getline(std::cin, text)) {
        int32_t count = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), true, false);
        if (count < 1 || count > static_cast<int32_t>(cp.n_ctx)) return 4;
        llama_memory_clear(llama_get_memory(ctx), true);
        auto batch = llama_batch_get_one(ids.data(), count);
        if (llama_decode(ctx, batch)) return 5;
        auto vector = llama_get_embeddings_ith(ctx, -1);
        if (!vector) return 6;
        std::fwrite(&count, sizeof(count), 1, stdout);
        std::fwrite(vector, sizeof(float), dimension, stdout);
        std::fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
