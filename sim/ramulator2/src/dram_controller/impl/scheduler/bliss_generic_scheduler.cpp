// BLISS scheduler adapted for the Generic controller (IScheduler interface).
// The original BLISS scheduler implements IBHScheduler, which only works with
// the BlockHammer controller. This version works with the Generic controller.
//
// Usage in YAML:
//   Controller:
//     impl: Generic
//     Scheduler:
//       impl: BLISS
//     plugins:
//       - impl: BLISS
//         blacklist_thresh: 4
//         unblacklist_cycles: 10000

#include <vector>

#include "base/base.h"
#include "dram_controller/controller.h"
#include "dram_controller/scheduler.h"
#include "dram_controller/impl/plugin/bliss/bliss.h"

namespace Ramulator {

class BLISSGenericScheduler : public IScheduler, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IScheduler, BLISSGenericScheduler, "BLISS", "BLISS Scheduler for Generic controller.")

  private:
    IDRAM* m_dram = nullptr;
    IBLISS* m_bliss = nullptr;

    int m_req_rd = -1;
    int m_req_wr = -1;

  public:
    void init() override { }

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      auto* ctrl = cast_parent<IDRAMController>();
      m_dram = ctrl->m_dram;

      m_req_rd = m_dram->m_requests("read");
      m_req_wr = m_dram->m_requests("write");

      // Find the BLISS plugin in the controller's plugin list
      for (auto* plugin : ctrl->m_plugins) {
        m_bliss = dynamic_cast<IBLISS*>(plugin);
        if (m_bliss) break;
      }

      if (!m_bliss) {
        throw ConfigurationError(
            "[BLISSGenericScheduler] Requires BLISS plugin. Add to YAML:\n"
            "  plugins:\n"
            "    - impl: BLISS\n"
            "      blacklist_thresh: 4\n"
            "      unblacklist_cycles: 10000");
      }
    }

    ReqBuffer::iterator compare(ReqBuffer::iterator req1, ReqBuffer::iterator req2) override {
      // Priority 1: safe (not blacklisted) over unsafe
      bool safe1 = !is_blacklisted_rw(req1);
      bool safe2 = !is_blacklisted_rw(req2);
      if (safe1 ^ safe2)
        return safe1 ? req1 : req2;

      // Priority 2: ready (command can issue now) over not ready
      bool ready1 = m_dram->check_ready(req1->command, req1->addr_vec);
      bool ready2 = m_dram->check_ready(req2->command, req2->addr_vec);
      if (ready1 ^ ready2)
        return ready1 ? req1 : req2;

      // Fallback: FCFS
      return (req1->arrive <= req2->arrive) ? req1 : req2;
    }

    ReqBuffer::iterator get_best_request(ReqBuffer& buffer) override {
      if (buffer.size() == 0)
        return buffer.end();

      for (auto& req : buffer) {
        req.command = m_dram->get_preq_command(req.final_command, req.addr_vec);
      }

      auto candidate = buffer.begin();
      for (auto next = std::next(buffer.begin(), 1); next != buffer.end(); next++) {
        candidate = compare(candidate, next);
      }
      return candidate;
    }

  private:
    bool is_blacklisted_rw(ReqBuffer::iterator& req) {
      bool is_rw = (req->type_id == m_req_rd || req->type_id == m_req_wr);
      return is_rw && m_bliss->is_blacklisted(req->source_id);
    }
};

}       // namespace Ramulator
