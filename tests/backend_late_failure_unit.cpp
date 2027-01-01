// backend_late_failure_unit.cpp - a graph that fails after graph_compute has
// returned must not be reported as a success.
//
// Metal submits work and only learns that a command buffer failed inside
// synchronize. This wraps the CPU backend to fail the same way, so it needs no
// GPU.

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>

namespace {

int  g_failures    = 0;
bool g_fail_next   = false;
bool g_has_error   = false;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

void late_synchronize(ggml_backend_t) {
    g_has_error = g_has_error || g_fail_next;
}

ggml_status late_get_status(ggml_backend_t) {
    return g_has_error ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS;
}

}  // namespace

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (backend == nullptr) {
        std::fprintf(stderr, "SETUP FAIL: no CPU backend\n");
        return EXIT_FAILURE;
    }

    ggml_init_params params = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, /*no_alloc=*/true };
    ggml_context *   ctx    = ggml_init(params);
    ggml_tensor *    a      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor *    b      = ggml_add(ctx, a, a);
    ggml_cgraph *    graph  = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, b);

    ggml_backend_sched_t sched = ggml_backend_sched_new(&backend, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, false);

    // A backend without get_status keeps working.
    CHECK(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

    backend->iface.synchronize = late_synchronize;
    backend->iface.get_status  = late_get_status;
    CHECK(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

    g_fail_next = true;
    CHECK(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_FAILED);
    g_has_error = false;
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_FAILED);

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_free(backend);

    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
