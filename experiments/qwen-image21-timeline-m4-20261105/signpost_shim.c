// os_signpost C shim for the Qwen-Image-2.1 / M4 timeline analysis.
//
// Python cannot call os_signpost_interval_begin/end: both the signpost name and
// the format string must be compile-time literals for clang's
// __builtin_os_log_format. This shim exposes one begin/end pair per operator
// kind, each using a literal name, and passes the operator identity (step,
// block index) as format arguments. Begin returns the signpost id that end
// takes, so Python can keep nested spans correct.
//
// Build (Apple target only):
//   clang -dynamiclib -O2 -o libqwenimg_signpost.dylib signpost_shim.c
//
// Category is PointsOfInterest (OS_LOG_CATEGORY_POINTS_OF_INTEREST) so
// Instruments' Points of Interest instrument and Metal System Trace record
// them. When no performance tool is attached os_signpost_enabled() is false
// and the emission path is skipped.

#include <os/signpost.h>
#include <stdatomic.h>
#include <stdint.h>

#define SUBSYSTEM "com.enginetailor.qwen-image21.timeline"

static os_log_t g_log = NULL;
static _Atomic uint64_t g_next_id = 1;

static os_log_t qsp_log(void) {
    if (g_log == NULL) {
        g_log = os_log_create(SUBSYSTEM, OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    }
    return g_log;
}

static uint64_t qsp_new_id(void) {
    return atomic_fetch_add_explicit(&g_next_id, 1, memory_order_relaxed);
}

// Begin: allocate an id, emit the interval begin, return the id.
#define QSP_BEGIN(fn, sname, fmt, ...)                                        \
    uint64_t fn(void) {                                                       \
        os_log_t log = qsp_log();                                             \
        uint64_t id = qsp_new_id();                                           \
        if (os_signpost_enabled(log)) {                                       \
            os_signpost_interval_begin(log, id, sname, fmt, ##__VA_ARGS__);   \
        }                                                                     \
        return id;                                                            \
    }

#define QSP_BEGIN_I(fn, sname, fmt, argname)                                  \
    uint64_t fn(int argname) {                                                \
        os_log_t log = qsp_log();                                             \
        uint64_t id = qsp_new_id();                                           \
        if (os_signpost_enabled(log)) {                                       \
            os_signpost_interval_begin(log, id, sname, fmt, argname);         \
        }                                                                     \
        return id;                                                            \
    }

// End: emit with the same literal name. The format is not required to match.
#define QSP_END(fn, sname)                                                    \
    void fn(uint64_t id) {                                                    \
        os_log_t log = qsp_log();                                             \
        if (os_signpost_enabled(log)) {                                       \
            os_signpost_interval_end(log, id, sname);                         \
        }                                                                     \
    }

QSP_BEGIN(qsp_anchor_begin, "anchor", "")
QSP_END(qsp_anchor_end, "anchor")

QSP_BEGIN(qsp_request_begin, "request", "")
QSP_END(qsp_request_end, "request")

QSP_BEGIN(qsp_prompt_encode_begin, "prompt_encode", "")
QSP_END(qsp_prompt_encode_end, "prompt_encode")

QSP_BEGIN(qsp_projection_pack_begin, "projection_pack", "")
QSP_END(qsp_projection_pack_end, "projection_pack")

QSP_BEGIN(qsp_text_cache_begin, "text_cache", "")
QSP_END(qsp_text_cache_end, "text_cache")

QSP_BEGIN_I(qsp_step_begin, "denoise_step", "t=%{public}d", t)
QSP_END(qsp_step_end, "denoise_step")

QSP_BEGIN_I(qsp_block_begin, "block", "b=%{public}d", b)
QSP_END(qsp_block_end, "block")

QSP_BEGIN_I(qsp_text_block_begin, "text_block", "b=%{public}d", b)
QSP_END(qsp_text_block_end, "text_block")

QSP_BEGIN_I(qsp_attention_begin, "attention", "b=%{public}d", b)
QSP_END(qsp_attention_end, "attention")

QSP_BEGIN_I(qsp_text_attn_begin, "text_attn", "b=%{public}d", b)
QSP_END(qsp_text_attn_end, "text_attn")

QSP_BEGIN_I(qsp_mlp_begin, "mlp", "b=%{public}d", b)
QSP_END(qsp_mlp_end, "mlp")

QSP_BEGIN(qsp_final_norm_begin, "final_norm", "")
QSP_END(qsp_final_norm_end, "final_norm")

QSP_BEGIN(qsp_proj_head_begin, "proj_head", "")
QSP_END(qsp_proj_head_end, "proj_head")

QSP_BEGIN(qsp_vae_begin, "vae_decode", "")
QSP_END(qsp_vae_end, "vae_decode")

QSP_BEGIN(qsp_to_image_begin, "to_image", "")
QSP_END(qsp_to_image_end, "to_image")

QSP_BEGIN(qsp_eval_begin, "mx_eval", "")
QSP_END(qsp_eval_end, "mx_eval")
