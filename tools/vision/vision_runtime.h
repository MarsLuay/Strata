#pragma once
#include <cstddef>
#include <cstdint>

// Stable C ABI. Embeddings are borrowed from mtmd and remain valid only
// during the synchronous sink callback. No C++ objects cross the ABI.
extern "C" {
typedef int (*strata_vision_sink)(void *user, const float *data,
                                  int32_t tokens, int32_t nx, int32_t ny,
                                  int32_t width);
typedef int (*strata_vision_encode)(void *ctx, const char *image,
                                    strata_vision_sink sink, void *user,
                                    char *error, size_t error_capacity);
int strata_vision_run(void *ctx, int32_t width, strata_vision_encode encode);
int strata_vision_calibrate(int argc, char **argv);
int strata_vision_schedule(int argc, char **argv);
}
