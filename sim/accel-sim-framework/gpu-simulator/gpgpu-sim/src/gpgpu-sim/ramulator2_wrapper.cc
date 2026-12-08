// C++20 implementation of the Ramulator2 C-linkage wrapper.
// Compiled separately with -std=c++20 to isolate C++20 dependencies.

#include "ramulator2_wrapper.h"

#include <cstdio>
#include <functional>
#include <string>
#include <unordered_map>

#include "base/config.h"
#include "base/factory.h"
#include "base/request.h"
#include "frontend/frontend.h"
#include "memory_system/memory_system.h"

struct ramulator2_instance {
  Ramulator::IFrontEnd *frontend;
  Ramulator::IMemorySystem *memory_system;
  int pending;  // count of inflight requests
};

// Per-request context: stores the user callback and payload
struct req_context {
  ramulator2_callback user_cb;
  void *user_payload;
};

extern "C" {

ramulator2_handle ramulator2_create(const char *config_path) {
  try {
    YAML::Node config =
        Ramulator::Config::parse_config_file(std::string(config_path), {});
    Ramulator::IFrontEnd *frontend = Ramulator::Factory::create_frontend(config);
    Ramulator::IMemorySystem *memsys =
        Ramulator::Factory::create_memory_system(config);
    frontend->connect_memory_system(memsys);
    memsys->connect_frontend(frontend);

    auto *inst = new ramulator2_instance;
    inst->frontend = frontend;
    inst->memory_system = memsys;
    inst->pending = 0;
    return static_cast<ramulator2_handle>(inst);
  } catch (const std::exception &e) {
    fprintf(stderr, "ramulator2_create failed: %s\n", e.what());
    return nullptr;
  }
}

void ramulator2_destroy(ramulator2_handle handle) {
  if (!handle) return;
  auto *inst = static_cast<ramulator2_instance *>(handle);
  delete inst->frontend;
  delete inst->memory_system;
  delete inst;
}

int ramulator2_send(ramulator2_handle handle, int is_write, long long addr,
                    void *payload, ramulator2_callback cb) {
  auto *inst = static_cast<ramulator2_instance *>(handle);
  int type_id =
      is_write ? Ramulator::Request::Type::Write : Ramulator::Request::Type::Read;

  // Capture callback context
  auto *ctx = new req_context{cb, payload};

  // Build the Ramulator2 callback lambda
  auto ramulator_cb = [inst, ctx](Ramulator::Request &req) {
    if (ctx->user_cb) {
      ctx->user_cb(req.addr, ctx->user_payload);
    }
    inst->pending--;
    delete ctx;
  };

  bool accepted = inst->frontend->receive_external_requests(
      type_id, static_cast<Ramulator::Addr_t>(addr), 0, ramulator_cb);

  if (accepted) {
    inst->pending++;
    return 1;
  } else {
    delete ctx;
    return 0;
  }
}

void ramulator2_tick(ramulator2_handle handle) {
  auto *inst = static_cast<ramulator2_instance *>(handle);
  inst->memory_system->tick();
}

int ramulator2_pending_count(ramulator2_handle handle) {
  auto *inst = static_cast<ramulator2_instance *>(handle);
  return inst->pending;
}

void ramulator2_finalize(ramulator2_handle handle) {
  if (!handle) return;
  auto *inst = static_cast<ramulator2_instance *>(handle);
  inst->frontend->finalize();
  inst->memory_system->finalize();
}

}  // extern "C"
