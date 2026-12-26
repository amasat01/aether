/* The writer door: what a backend library names of the writers. Each wing crate defines its own `aw_wing_<id>`; a backend
 * names its own wing and no other. Texts cross as raw buffers owned by the writers, records as JSON text. */
#ifndef AETHER_WRITER_H
#define AETHER_WRITER_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct rx_ctx rx_ctx;                      /* raptor_ir.h */
typedef struct aw_wing aw_wing;                      /* opaque: one per wing crate, static, never freed */
typedef struct { char* bytes; size_t len; } aw_text;           /* owned by the writers; aw_text_free releases it */
typedef struct { uint32_t struct_size; aw_text text; aw_text body; aw_text entry; aw_text facts; } aw_written;
/* The status of a call: 0, or the kind of the refusal. */
#define AW_NOT_WRITTEN 1
#define AW_BAD_REQUEST 2
#define AW_FAULT 3
/* Each wing crate defines exactly one of these; a backend crate names its own and no other. */
const aw_wing* aw_wing_host(void);
const aw_wing* aw_wing_device(void);
const aw_wing* aw_wing_c(void);
/* 0: `out` holds the wing's facts record. Otherwise `out` holds the refusal {"kind","reason"}. */
int aw_wing_facts(const aw_wing* wing, aw_text* out);
/* 0: `out` holds the unit's text, body, entry and facts (one JSON object: the unit's target word, mode, vectorised, box and
 * what the writer decided about it). Otherwise `out->facts` holds the refusal {"kind","reason"} and the rest is empty. */
int aw_render(const aw_wing* wing, rx_ctx* ctx, uint32_t walk, const char* unit, size_t unit_len, aw_written* out);
/* Calls of the core, no wing. Each answers 0 with its text in `out`, or the kind with the refusal {"kind","reason"}. */
/* Before the unit exists: the planes of group node `group` for a unit of sinks `sinks` ([node, ...]);
 * {"group": node, "work_arrays": [{node, dtype, lanes}], "hoisted_planes": [{role, name, rank, written}]} */
int aw_group_planes(rx_ctx* ctx, const char* sinks, size_t sinks_len, uint32_t group, aw_text* out);
/* `sizes`: [five whole numbers], or no text for the build's own; the C++ exports block of a library set,
 * after the include line it needs (the library's layout header). */
int aw_exports_block(const char* sizes, size_t sizes_len, aw_text* out);
/* The author-form text of kernel `name` over `n` statement nodes; `companions`: [[correction plane, plane it corrects], ...]
 * or no text. */
int aw_author_text(rx_ctx* ctx, const uint32_t* nodes, size_t n, const char* name, const char* companions,
                   size_t companions_len, aw_text* out);
void aw_text_free(aw_text* text);
void aw_written_free(aw_written* written);
#ifdef __cplusplus
}
#endif
#endif
