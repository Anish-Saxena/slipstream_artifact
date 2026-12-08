#include "dram_controller/controller.h"
#include "memory_system/memory_system.h"

#include <cstdio>
#include <cstdlib>

namespace Ramulator {

class GenericDRAMController final : public IDRAMController, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IDRAMController, GenericDRAMController, "Generic", "A generic DRAM controller.");
  private:
    std::deque<Request> pending;          // A queue for read requests that are about to finish (callback after RL)

    ReqBuffer m_active_buffer;            // Buffer for requests being served. This has the highest priority
    ReqBuffer m_priority_buffer;          // Buffer for high-priority requests (e.g., maintenance like refresh).
    ReqBuffer m_read_buffer;              // Read request buffer
    ReqBuffer m_write_buffer;             // Write request buffer

    int m_bank_addr_idx = -1;

    float m_wr_low_watermark;
    float m_wr_high_watermark;
    bool  m_is_write_mode = false;

    // Per-cycle command trace (env: RAMULATOR2_CMD_TRACE=<partition_id>)
    FILE* m_cmd_trace_file = nullptr;
    unsigned long long m_cmd_trace_count = 0;

    // Dual command bus (HBM row/column bus separation)
    bool m_dual_cmd_bus = false;
    int  m_dual_cmd_bus_cap = 4;              // max column accesses before allowing PRE
    std::vector<int> m_col_accesses_per_bank; // per-bank column access counter
    int m_num_pch = 0;
    int m_num_bg = 0;
    int m_num_banks = 0;

    size_t s_dual_issue_cycles = 0;
    size_t s_row_only_cycles = 0;
    size_t s_col_only_cycles = 0;
    size_t s_idle_cycles = 0;

    size_t s_row_hits = 0;
    size_t s_row_misses = 0;
    size_t s_row_conflicts = 0;
    size_t s_read_row_hits = 0;
    size_t s_read_row_misses = 0;
    size_t s_read_row_conflicts = 0;
    size_t s_write_row_hits = 0;
    size_t s_write_row_misses = 0;
    size_t s_write_row_conflicts = 0;

    size_t m_num_cores = 0;
    std::vector<size_t> s_read_row_hits_per_core;
    std::vector<size_t> s_read_row_misses_per_core;
    std::vector<size_t> s_read_row_conflicts_per_core;

    size_t s_num_read_reqs = 0;
    size_t s_num_write_reqs = 0;
    size_t s_num_other_reqs = 0;
    size_t s_queue_len = 0;
    size_t s_read_queue_len = 0;
    size_t s_write_queue_len = 0;
    size_t s_priority_queue_len = 0;
    float s_queue_len_avg = 0;
    float s_read_queue_len_avg = 0;
    float s_write_queue_len_avg = 0;
    float s_priority_queue_len_avg = 0;

    size_t s_read_latency = 0;
    float s_avg_read_latency = 0;


  public:
    void init() override {
      m_wr_low_watermark =  param<float>("wr_low_watermark").desc("Threshold for switching back to read mode.").default_val(0.2f);
      m_wr_high_watermark = param<float>("wr_high_watermark").desc("Threshold for switching to write mode.").default_val(0.8f);

      m_dual_cmd_bus = param<bool>("dual_cmd_bus").desc("Enable HBM dual command bus (separate row/column buses)").default_val(false);
      m_dual_cmd_bus_cap = param<int>("dual_cmd_bus_cap").desc("Max column accesses per row before allowing PRE").default_val(4);

      m_scheduler = create_child_ifce<IScheduler>();
      m_refresh = create_child_ifce<IRefreshManager>();
      m_rowpolicy = create_child_ifce<IRowPolicy>();

      if (m_config["plugins"]) {
        YAML::Node plugin_configs = m_config["plugins"];
        for (YAML::iterator it = plugin_configs.begin(); it != plugin_configs.end(); ++it) {
          m_plugins.push_back(create_child_ifce<IControllerPlugin>(*it));
        }
      }
    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      m_dram = memory_system->get_ifce<IDRAM>();
      m_bank_addr_idx = m_dram->m_levels("bank");
      m_priority_buffer.max_size = 512*3 + 32;

      m_num_cores = frontend->get_num_cores();

      s_read_row_hits_per_core.resize(m_num_cores, 0);
      s_read_row_misses_per_core.resize(m_num_cores, 0);
      s_read_row_conflicts_per_core.resize(m_num_cores, 0);

      register_stat(s_row_hits).name("row_hits_{}", m_channel_id);
      register_stat(s_row_misses).name("row_misses_{}", m_channel_id);
      register_stat(s_row_conflicts).name("row_conflicts_{}", m_channel_id);
      register_stat(s_read_row_hits).name("read_row_hits_{}", m_channel_id);
      register_stat(s_read_row_misses).name("read_row_misses_{}", m_channel_id);
      register_stat(s_read_row_conflicts).name("read_row_conflicts_{}", m_channel_id);
      register_stat(s_write_row_hits).name("write_row_hits_{}", m_channel_id);
      register_stat(s_write_row_misses).name("write_row_misses_{}", m_channel_id);
      register_stat(s_write_row_conflicts).name("write_row_conflicts_{}", m_channel_id);

      for (size_t core_id = 0; core_id < m_num_cores; core_id++) {
        register_stat(s_read_row_hits_per_core[core_id]).name("read_row_hits_core_{}", core_id);
        register_stat(s_read_row_misses_per_core[core_id]).name("read_row_misses_core_{}", core_id);
        register_stat(s_read_row_conflicts_per_core[core_id]).name("read_row_conflicts_core_{}", core_id);
      }

      register_stat(s_num_read_reqs).name("num_read_reqs_{}", m_channel_id);
      register_stat(s_num_write_reqs).name("num_write_reqs_{}", m_channel_id);
      register_stat(s_num_other_reqs).name("num_other_reqs_{}", m_channel_id);
      register_stat(s_queue_len).name("queue_len_{}", m_channel_id);
      register_stat(s_read_queue_len).name("read_queue_len_{}", m_channel_id);
      register_stat(s_write_queue_len).name("write_queue_len_{}", m_channel_id);
      register_stat(s_priority_queue_len).name("priority_queue_len_{}", m_channel_id);
      register_stat(s_queue_len_avg).name("queue_len_avg_{}", m_channel_id);
      register_stat(s_read_queue_len_avg).name("read_queue_len_avg_{}", m_channel_id);
      register_stat(s_write_queue_len_avg).name("write_queue_len_avg_{}", m_channel_id);
      register_stat(s_priority_queue_len_avg).name("priority_queue_len_avg_{}", m_channel_id);

      register_stat(s_read_latency).name("read_latency_{}", m_channel_id);
      register_stat(s_avg_read_latency).name("avg_read_latency_{}", m_channel_id);

      // Initialize dual command bus per-bank tracking
      if (m_dual_cmd_bus) {
        // Extract org counts from DRAM: pseudochannel(1), bankgroup(2), bank(3)
        const auto& org = m_dram->m_organization;
        int pch_idx = m_dram->m_levels("pseudochannel");
        int bg_idx  = m_dram->m_levels("bankgroup");
        int bank_idx = m_dram->m_levels("bank");
        m_num_pch   = org.count[pch_idx];
        m_num_bg    = org.count[bg_idx];
        m_num_banks = org.count[bank_idx];
        int total_banks = m_num_pch * m_num_bg * m_num_banks;
        m_col_accesses_per_bank.resize(total_banks, 0);

        register_stat(s_dual_issue_cycles).name("dual_issue_cycles_{}", m_channel_id);
        register_stat(s_row_only_cycles).name("row_only_cycles_{}", m_channel_id);
        register_stat(s_col_only_cycles).name("col_only_cycles_{}", m_channel_id);
        register_stat(s_idle_cycles).name("idle_cycles_{}", m_channel_id);

        std::fprintf(stdout, "DUAL_CMD_BUS: Enabled for channel %d (pch=%d, bg=%d, banks=%d, cap=%d)\n",
                     m_channel_id, m_num_pch, m_num_bg, m_num_banks, m_dual_cmd_bus_cap);
      }

      // Command trace: set RAMULATOR2_CMD_TRACE=<partition_id> to enable.
      // Uses RAMULATOR2_THIS_PARTITION (set by accel-sim's ramulator_dram.cc) to
      // only trace the selected partition's controller.
      const char* cmd_env = std::getenv("RAMULATOR2_CMD_TRACE");
      const char* part_env = std::getenv("RAMULATOR2_THIS_PARTITION");
      if (cmd_env && part_env) {
        int trace_part = std::atoi(cmd_env);
        int this_part = std::atoi(part_env);
        if (trace_part >= 0 && this_part == trace_part) {
          m_cmd_trace_file = std::fopen("ramulator2_cmd_trace.csv", "w");
          if (m_cmd_trace_file) {
            std::fprintf(m_cmd_trace_file,
                         "cycle,cmd,bus,pch,bg,bank,row,col,is_write_mode,rd_buf,wr_buf,act_buf,pending\n");
            std::fflush(m_cmd_trace_file);
            std::fprintf(stdout, "RAMULATOR2_CMD_TRACE: Tracing partition %d commands to ramulator2_cmd_trace.csv\n",
                         trace_part);
          }
        }
      }
    };

    bool send(Request& req) override {
      req.final_command = m_dram->m_request_translations(req.type_id);

      switch (req.type_id) {
        case Request::Type::Read: {
          s_num_read_reqs++;
          break;
        }
        case Request::Type::Write: {
          s_num_write_reqs++;
          break;
        }
        default: {
          s_num_other_reqs++;
          break;
        }
      }

      // Forward existing write requests to incoming read requests
      if (req.type_id == Request::Type::Read) {
        auto compare_addr = [req](const Request& wreq) {
          return wreq.addr == req.addr;
        };
        if (std::find_if(m_write_buffer.begin(), m_write_buffer.end(), compare_addr) != m_write_buffer.end()) {
          // The request will depart at the next cycle
          req.depart = m_clk + 1;
          pending.push_back(req);
          return true;
        }
      }

      // Else, enqueue them to corresponding buffer based on request type id
      bool is_success = false;
      req.arrive = m_clk;
      if        (req.type_id == Request::Type::Read) {
        is_success = m_read_buffer.enqueue(req);
      } else if (req.type_id == Request::Type::Write) {
        is_success = m_write_buffer.enqueue(req);
      } else {
        throw std::runtime_error("Invalid request type!");
      }
      if (!is_success) {
        // We could not enqueue the request
        req.arrive = -1;
        return false;
      }

      return true;
    };

    bool priority_send(Request& req) override {
      req.final_command = m_dram->m_request_translations(req.type_id);

      bool is_success = false;
      is_success = m_priority_buffer.enqueue(req);
      return is_success;
    }

    void tick() override {
      m_clk++;

      // Update statistics
      s_queue_len += m_read_buffer.size() + m_write_buffer.size() + m_priority_buffer.size() + pending.size();
      s_read_queue_len += m_read_buffer.size() + pending.size();
      s_write_queue_len += m_write_buffer.size();
      s_priority_queue_len += m_priority_buffer.size();

      // 1. Serve completed reads
      serve_completed_reads();

      m_refresh->tick();

      if (!m_dual_cmd_bus) {
        // ============================================================
        // ORIGINAL SINGLE-BUS PATH — completely unchanged
        // ============================================================

        // 2. Try to find a request to serve.
        ReqBuffer::iterator req_it;
        ReqBuffer* buffer = nullptr;
        bool request_found = schedule_request(req_it, buffer);

        // 2.1 Take row policy action
        m_rowpolicy->update(request_found, req_it);

        // 3. Update all plugins
        for (auto plugin : m_plugins) {
          plugin->update(request_found, req_it);
        }

        // 4. Finally, issue the commands to serve the request
        if (request_found) {
          // If we find a real request to serve
          if (req_it->is_stat_updated == false) {
            update_request_stats(req_it);
          }
          m_dram->issue_command(req_it->command, req_it->addr_vec);

          // Log command to trace
          log_command(req_it, "SINGLE");

          // If we are issuing the last command, set depart clock cycle and move the request to the pending queue
          handle_post_issue(req_it, buffer);

        } else {
          log_idle_cycle();
        }

        return;
      }

      // ============================================================
      // DUAL-BUS PATH — separate row (ACT/PRE) and column (RD/WR) buses
      // ============================================================

      // Check refresh first — blocks BOTH buses
      if (m_priority_buffer.size() != 0) {
        auto pri_it = m_priority_buffer.begin();
        pri_it->command = m_dram->get_preq_command(pri_it->final_command, pri_it->addr_vec);

        if (m_dram->check_ready(pri_it->command, pri_it->addr_vec)) {
          // Refresh command is ready — issue it on row bus, block column bus
          m_dram->issue_command(pri_it->command, pri_it->addr_vec);

          // Row policy + plugins see this as the sole command
          m_rowpolicy->update(true, pri_it);
          for (auto plugin : m_plugins) {
            plugin->update(true, pri_it);
          }

          log_command(pri_it, "ROW");
          handle_post_issue(pri_it, &m_priority_buffer);
          s_row_only_cycles++;
          return;
        } else {
          // Refresh pending but not ready — block both buses
          ReqBuffer::iterator dummy_it = m_active_buffer.end();
          m_rowpolicy->update(false, dummy_it);
          for (auto plugin : m_plugins) {
            plugin->update(false, dummy_it);
          }
          log_idle_cycle();
          s_idle_cycles++;
          return;
        }
      }

      // Prepare command fields for scheduling: call get_best_request on both buffers
      // to populate req.command for all entries via the scheduler's side effects
      set_write_mode();
      auto& rw_buffer = m_is_write_mode ? m_write_buffer : m_read_buffer;

      // Let scheduler set command fields on active buffer and rw_buffer
      // (get_best_request calls get_preq_command on all entries as a side effect)
      auto sched_active_it = m_scheduler->get_best_request(m_active_buffer);
      auto sched_rw_it = m_scheduler->get_best_request(rw_buffer);

      // Schedule column bus (RD/WR)
      ReqBuffer::iterator col_it;
      ReqBuffer* col_buffer = nullptr;
      bool col_found = schedule_column_command(col_it, col_buffer, sched_active_it, sched_rw_it, rw_buffer);

      // Schedule row bus (ACT/PRE)
      ReqBuffer::iterator row_it;
      ReqBuffer* row_buffer = nullptr;
      bool row_found = schedule_row_command(row_it, row_buffer, rw_buffer, col_it, col_found);

      // Safety: if both target the same bank, drop the row command
      if (col_found && row_found && same_bank(col_it->addr_vec, row_it->addr_vec)) {
        row_found = false;
      }

      // Update row policy + plugins (column command is primary)
      if (col_found) {
        m_rowpolicy->update(true, col_it);
        for (auto plugin : m_plugins) {
          plugin->update(true, col_it);
        }
      } else if (row_found) {
        m_rowpolicy->update(true, row_it);
        for (auto plugin : m_plugins) {
          plugin->update(true, row_it);
        }
      } else {
        ReqBuffer::iterator dummy_it = m_active_buffer.end();
        m_rowpolicy->update(false, dummy_it);
        for (auto plugin : m_plugins) {
          plugin->update(false, dummy_it);
        }
      }

      // Issue column command first, then row command
      if (col_found) {
        if (col_it->is_stat_updated == false) {
          update_request_stats(col_it);
        }
        m_dram->issue_command(col_it->command, col_it->addr_vec);
        log_command(col_it, "COL");

        // Track per-bank column accesses
        if (m_dram->m_command_meta(col_it->command).is_accessing) {
          m_col_accesses_per_bank[get_flat_bank_id(col_it->addr_vec)]++;
        }

        handle_post_issue(col_it, col_buffer);
      }

      if (row_found) {
        if (row_it->is_stat_updated == false) {
          update_request_stats(row_it);
        }
        m_dram->issue_command(row_it->command, row_it->addr_vec);
        log_command(row_it, "ROW");

        // Reset counter on PRE
        if (m_dram->m_command_meta(row_it->command).is_closing) {
          m_col_accesses_per_bank[get_flat_bank_id(row_it->addr_vec)] = 0;
        }

        handle_post_issue(row_it, row_buffer);
      }

      // Update dual-bus stats
      if (col_found && row_found) {
        s_dual_issue_cycles++;
      } else if (col_found) {
        s_col_only_cycles++;
      } else if (row_found) {
        s_row_only_cycles++;
      } else {
        s_idle_cycles++;
        log_idle_cycle();
      }
    };


  private:
    // ============================================================
    // Dual command bus helper functions
    // ============================================================

    /**
     * @brief    Classifies a command as row bus (ACT/PRE) vs column bus (RD/WR)
     * @details  Row bus: ACT (is_opening), PRE/PREA (is_closing && !is_accessing)
     *           Column bus: RD/WR (is_accessing), RDA/WRA (is_accessing && is_closing)
     */
    bool is_row_command(int command) {
      return !m_dram->m_command_meta(command).is_accessing;
    }

    /**
     * @brief    Compute flat bank index for per-bank tracking
     */
    int get_flat_bank_id(const AddrVec_t& addr_vec) {
      int pch  = addr_vec[1];
      int bg   = addr_vec[2];
      int bank = addr_vec[3];
      return pch * (m_num_bg * m_num_banks) + bg * m_num_banks + bank;
    }

    /**
     * @brief    Check if two addr_vecs target the same bank
     */
    bool same_bank(const AddrVec_t& a, const AddrVec_t& b) {
      for (int i = 0; i <= m_bank_addr_idx; i++) {
        if (a[i] != b[i]) return false;
      }
      return true;
    }

    /**
     * @brief    Check if a closing command conflicts with requests in the active buffer
     * @details  Extracted from original schedule_request lines 440-458
     */
    bool conflicts_with_active_buffer(ReqBuffer::iterator& req_it) {
      if (!m_dram->m_command_meta(req_it->command).is_closing) return false;
      auto& rowgroup = req_it->addr_vec;
      for (auto _it = m_active_buffer.begin(); _it != m_active_buffer.end(); _it++) {
        auto& _it_rowgroup = _it->addr_vec;
        bool is_matching = true;
        for (int i = 0; i < m_bank_addr_idx + 1; i++) {
          if (_it_rowgroup[i] != rowgroup[i] && _it_rowgroup[i] != -1 && rowgroup[i] != -1) {
            is_matching = false;
            break;
          }
        }
        if (is_matching) {
          return true;
        }
      }
      return false;
    }

    /**
     * @brief    Check if a buffer has pending row-hit requests to the same bank as a PRE request
     */
    bool has_pending_row_hits(ReqBuffer::iterator& pre_req, ReqBuffer& buffer) {
      for (auto it = buffer.begin(); it != buffer.end(); it++) {
        if (&(*it) == &(*pre_req)) continue;  // skip the PRE request itself
        if (!same_bank(it->addr_vec, pre_req->addr_vec)) continue;
        // Check if this request is a row hit (same row is open)
        if (m_dram->check_rowbuffer_hit(it->final_command, it->addr_vec))
          return true;
      }
      return false;
    }

    /**
     * @brief    Handle post-issue bookkeeping (move to pending/active, remove from buffer)
     */
    void handle_post_issue(ReqBuffer::iterator& req_it, ReqBuffer* buffer) {
      if (req_it->command == req_it->final_command) {
        if (req_it->type_id == Request::Type::Read) {
          req_it->depart = m_clk + m_dram->m_read_latency;
          pending.push_back(*req_it);
        } else if (req_it->type_id == Request::Type::Write) {
          if (req_it->callback) {
            req_it->callback(*req_it);
          }
        }
        buffer->remove(req_it);
      } else {
        if (m_dram->m_command_meta(req_it->command).is_opening) {
          if (m_active_buffer.enqueue(*req_it)) {
            buffer->remove(req_it);
          }
        }
      }
    }

    /**
     * @brief    Log a command to the trace file
     */
    void log_command(ReqBuffer::iterator& req_it, const char* bus_label) {
      if (!m_cmd_trace_file) return;
      const auto& av = req_it->addr_vec;
      int pch = (av.size() > 1) ? av[1] : -1;
      int bg  = (av.size() > 2) ? av[2] : -1;
      int bank = (av.size() > 3) ? av[3] : -1;
      int row = (av.size() > 4) ? av[4] : -1;
      int col = (av.size() > 5) ? av[5] : -1;
      std::string_view cmd_name = m_dram->m_commands(req_it->command);
      std::fprintf(m_cmd_trace_file, "%lld,%.*s,%s,%d,%d,%d,%d,%d,%d,%zu,%zu,%zu,%zu\n",
                   m_clk,
                   (int)cmd_name.size(), cmd_name.data(),
                   bus_label,
                   pch, bg, bank, row, col,
                   (int)m_is_write_mode,
                   m_read_buffer.size(), m_write_buffer.size(),
                   m_active_buffer.size(), pending.size());
      if (++m_cmd_trace_count % 50000 == 0)
        std::fflush(m_cmd_trace_file);
    }

    /**
     * @brief    Log an idle cycle to the trace file
     */
    void log_idle_cycle() {
      if (!m_cmd_trace_file) return;
      std::fprintf(m_cmd_trace_file, "%lld,IDLE,NONE,-1,-1,-1,-1,-1,%d,%zu,%zu,%zu,%zu\n",
                   m_clk, (int)m_is_write_mode,
                   m_read_buffer.size(), m_write_buffer.size(),
                   m_active_buffer.size(), pending.size());
      if (++m_cmd_trace_count % 50000 == 0)
        std::fflush(m_cmd_trace_file);
    }

    /**
     * @brief    Schedule a column bus command (RD/WR)
     * @details  Checks active buffer first (already ACT'd), then rw_buffer for row hits
     */
    bool schedule_column_command(ReqBuffer::iterator& col_it, ReqBuffer*& col_buffer,
                                 ReqBuffer::iterator& sched_active_it,
                                 ReqBuffer::iterator& sched_rw_it,
                                 ReqBuffer& rw_buffer) {
      // 1. Check active buffer — requests already ACT'd, waiting for RD/WR timing
      if (sched_active_it != m_active_buffer.end()) {
        // The scheduler picked the best request; its command should be RD/WR (column)
        if (!is_row_command(sched_active_it->command) &&
            m_dram->check_ready(sched_active_it->command, sched_active_it->addr_vec)) {
          col_it = sched_active_it;
          col_buffer = &m_active_buffer;
          return true;
        }
      }

      // 2. Check rw_buffer for ready column commands (row hits — no ACT needed)
      // get_best_request already set req.command for all entries via get_preq_command
      for (auto it = rw_buffer.begin(); it != rw_buffer.end(); it++) {
        if (!is_row_command(it->command) &&
            m_dram->check_ready(it->command, it->addr_vec)) {
          col_it = it;
          col_buffer = &rw_buffer;
          return true;
        }
      }

      return false;
    }

    /**
     * @brief    Schedule a row bus command (ACT/PRE)
     * @details  Scans rw_buffer for requests needing ACT or PRE, with row-hit protection
     */
    bool schedule_row_command(ReqBuffer::iterator& row_it, ReqBuffer*& row_buffer,
                              ReqBuffer& rw_buffer,
                              ReqBuffer::iterator& col_it, bool col_found) {
      // Scan rw_buffer for entries where command is a row command and ready
      for (auto it = rw_buffer.begin(); it != rw_buffer.end(); it++) {
        if (!is_row_command(it->command)) continue;
        if (!m_dram->check_ready(it->command, it->addr_vec)) continue;

        // For PRE commands, apply guards
        if (m_dram->m_command_meta(it->command).is_closing) {
          // Guard 1: don't close a row with pending active buffer requests
          if (conflicts_with_active_buffer(it)) continue;

          // Guard 2: row-hit protection with cap
          int flat_bank = get_flat_bank_id(it->addr_vec);
          if (m_col_accesses_per_bank[flat_bank] < m_dual_cmd_bus_cap) {
            // Cap not reached — check if there are pending row hits
            if (has_pending_row_hits(it, rw_buffer)) continue;
          }
          // Cap reached OR no more row hits → allow PRE
        }

        row_it = it;
        row_buffer = &rw_buffer;
        return true;
      }

      // Also check active buffer for row commands (e.g., if scheduler picked a request
      // whose prereq is still a row command — unlikely but possible)
      for (auto it = m_active_buffer.begin(); it != m_active_buffer.end(); it++) {
        if (!is_row_command(it->command)) continue;
        if (!m_dram->check_ready(it->command, it->addr_vec)) continue;
        if (m_dram->m_command_meta(it->command).is_closing && conflicts_with_active_buffer(it)) continue;

        row_it = it;
        row_buffer = &m_active_buffer;
        return true;
      }

      return false;
    }

    // ============================================================
    // Original helper functions (unchanged)
    // ============================================================

    /**
     * @brief    Helper function to check if a request is hitting an open row
     */
    bool is_row_hit(ReqBuffer::iterator& req)
    {
        return m_dram->check_rowbuffer_hit(req->final_command, req->addr_vec);
    }
    /**
     * @brief    Helper function to check if a request is opening a row
    */
    bool is_row_open(ReqBuffer::iterator& req)
    {
        return m_dram->check_node_open(req->final_command, req->addr_vec);
    }

    void update_request_stats(ReqBuffer::iterator& req)
    {
      req->is_stat_updated = true;

      if (req->type_id == Request::Type::Read)
      {
        if (is_row_hit(req)) {
          s_read_row_hits++;
          s_row_hits++;
          if (req->source_id != -1)
            s_read_row_hits_per_core[req->source_id]++;
        } else if (is_row_open(req)) {
          s_read_row_conflicts++;
          s_row_conflicts++;
          if (req->source_id != -1)
            s_read_row_conflicts_per_core[req->source_id]++;
        } else {
          s_read_row_misses++;
          s_row_misses++;
          if (req->source_id != -1)
            s_read_row_misses_per_core[req->source_id]++;
        }
      }
      else if (req->type_id == Request::Type::Write)
      {
        if (is_row_hit(req)) {
          s_write_row_hits++;
          s_row_hits++;
        } else if (is_row_open(req)) {
          s_write_row_conflicts++;
          s_row_conflicts++;
        } else {
          s_write_row_misses++;
          s_row_misses++;
        }
      }
    }

    /**
     * @brief    Helper function to serve the completed read requests
     * @details
     * This function is called at the beginning of the tick() function.
     * It checks the pending queue to see if the top request has received data from DRAM.
     * If so, it finishes this request by calling its callback and poping it from the pending queue.
     */
    void serve_completed_reads() {
      if (pending.size()) {
        // Check the first pending request
        auto& req = pending[0];
        if (req.depart <= m_clk) {
          // Request received data from dram
          if (req.depart - req.arrive > 1) {
            // Check if this requests accesses the DRAM or is being forwarded.
            // TODO add the stats back
            s_read_latency += req.depart - req.arrive;
          }

          if (req.callback) {
            // If the request comes from outside (e.g., processor), call its callback
            req.callback(req);
          }
          // Finally, remove this request from the pending queue
          pending.pop_front();
        }
      };
    };


    /**
     * @brief    Checks if we need to switch to write mode
     *
     */
    void set_write_mode() {
      if (!m_is_write_mode) {
        if ((m_write_buffer.size() > m_wr_high_watermark * m_write_buffer.max_size) || m_read_buffer.size() == 0) {
          m_is_write_mode = true;
        }
      } else {
        if ((m_write_buffer.size() < m_wr_low_watermark * m_write_buffer.max_size) && m_read_buffer.size() != 0) {
          m_is_write_mode = false;
        }
      }
    };


    /**
     * @brief    Helper function to find a request to schedule from the buffers.
     *           Used only in single-bus mode.
     */
    bool schedule_request(ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) {
      bool request_found = false;
      // 2.1    First, check the act buffer to serve requests that are already activating (avoid useless ACTs)
      if (req_it= m_scheduler->get_best_request(m_active_buffer); req_it != m_active_buffer.end()) {
        if (m_dram->check_ready(req_it->command, req_it->addr_vec)) {
          request_found = true;
          req_buffer = &m_active_buffer;
        }
      }

      // 2.2    If no requests can be scheduled from the act buffer, check the rest of the buffers
      if (!request_found) {
        // 2.2.1    We first check the priority buffer to prioritize e.g., maintenance requests
        if (m_priority_buffer.size() != 0) {
          req_buffer = &m_priority_buffer;
          req_it = m_priority_buffer.begin();
          req_it->command = m_dram->get_preq_command(req_it->final_command, req_it->addr_vec);

          request_found = m_dram->check_ready(req_it->command, req_it->addr_vec);
          if (!request_found & m_priority_buffer.size() != 0) {
            return false;
          }
        }

        // 2.2.1    If no request to be scheduled in the priority buffer, check the read and write buffers.
        if (!request_found) {
          // Query the write policy to decide which buffer to serve
          set_write_mode();
          auto& buffer = m_is_write_mode ? m_write_buffer : m_read_buffer;
          if (req_it = m_scheduler->get_best_request(buffer); req_it != buffer.end()) {
            request_found = m_dram->check_ready(req_it->command, req_it->addr_vec);
            req_buffer = &buffer;
          }
        }
      }

      // 2.3 If we find a request to schedule, we need to check if it will close an opened row in the active buffer.
      if (request_found) {
        if (m_dram->m_command_meta(req_it->command).is_closing) {
          auto& rowgroup = req_it->addr_vec;
          for (auto _it = m_active_buffer.begin(); _it != m_active_buffer.end(); _it++) {
            auto& _it_rowgroup = _it->addr_vec;
            bool is_matching = true;
            for (int i = 0; i < m_bank_addr_idx + 1 ; i++) {
              if (_it_rowgroup[i] != rowgroup[i] && _it_rowgroup[i] != -1 && rowgroup[i] != -1) {
                is_matching = false;
                break;
              }
            }
            if (is_matching) {
              request_found = false;
              break;
            }
          }
        }
      }

      return request_found;
    }

    void finalize() override {
      s_avg_read_latency = (float) s_read_latency / (float) s_num_read_reqs;

      s_queue_len_avg = (float) s_queue_len / (float) m_clk;
      s_read_queue_len_avg = (float) s_read_queue_len / (float) m_clk;
      s_write_queue_len_avg = (float) s_write_queue_len / (float) m_clk;
      s_priority_queue_len_avg = (float) s_priority_queue_len / (float) m_clk;

      if (m_cmd_trace_file) {
        std::fflush(m_cmd_trace_file);
        std::fclose(m_cmd_trace_file);
        m_cmd_trace_file = nullptr;
      }

      return;
    }

};

}   // namespace Ramulator
