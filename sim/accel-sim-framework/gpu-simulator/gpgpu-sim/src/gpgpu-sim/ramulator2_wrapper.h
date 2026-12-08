// C-linkage wrapper for Ramulator2
// Compiled with C++20 separately, linked as a shared library.
// This header is included by ramulator_dram.cc (compiled with C++0x).

#ifndef RAMULATOR2_WRAPPER_H
#define RAMULATOR2_WRAPPER_H

#ifdef __cplusplus
extern "C" {
#endif

typedef void *ramulator2_handle;
typedef void (*ramulator2_callback)(long long addr, void *payload);

// Create a Ramulator2 instance from a YAML config file.
// Returns an opaque handle, or NULL on failure.
ramulator2_handle ramulator2_create(const char *config_path);

// Destroy a Ramulator2 instance and free resources.
void ramulator2_destroy(ramulator2_handle handle);

// Send a memory request to Ramulator2.
// is_write: 0 for read, 1 for write
// addr: physical address (partition bits already stripped)
// payload: opaque pointer passed back in callback (e.g., mem_fetch*)
// cb: callback invoked when the request completes
// Returns 1 if accepted, 0 if the controller queue is full.
int ramulator2_send(ramulator2_handle handle, int is_write, long long addr,
                    void *payload, ramulator2_callback cb);

// Advance Ramulator2 by one clock cycle.
void ramulator2_tick(ramulator2_handle handle);

// Return the number of inflight (pending) requests.
int ramulator2_pending_count(ramulator2_handle handle);

// Finalize: print stats and clean up.
void ramulator2_finalize(ramulator2_handle handle);

#ifdef __cplusplus
}
#endif

#endif  // RAMULATOR2_WRAPPER_H
