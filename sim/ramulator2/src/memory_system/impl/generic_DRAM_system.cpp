#include "memory_system/memory_system.h"
#include "translation/translation.h"
#include "dram_controller/controller.h"
#include "addr_mapper/addr_mapper.h"
#include "dram/dram.h"

#include <cstdio>
#include <cstdlib>

namespace Ramulator {

class GenericDRAMSystem final : public IMemorySystem, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IMemorySystem, GenericDRAMSystem, "GenericDRAM", "A generic DRAM-based memory system.");

  protected:
    Clk_t m_clk = 0;
    IDRAM*  m_dram;
    IAddrMapper*  m_addr_mapper;
    std::vector<IDRAMController*> m_controllers;

    // Per-request channel trace (env: RAMULATOR2_TRACE_CHANNEL=<id>)
    FILE* m_trace_file = nullptr;
    int m_trace_channel = -1;
    unsigned long long m_trace_count = 0;

  public:
    int s_num_read_requests = 0;
    int s_num_write_requests = 0;
    int s_num_other_requests = 0;


  public:
    void init() override { 
      // Create device (a top-level node wrapping all channel nodes)
      m_dram = create_child_ifce<IDRAM>();
      m_addr_mapper = create_child_ifce<IAddrMapper>();

      int num_channels = m_dram->get_level_size("channel");   

      // Create memory controllers
      for (int i = 0; i < num_channels; i++) {
        IDRAMController* controller = create_child_ifce<IDRAMController>();
        controller->m_impl->set_id(fmt::format("Channel {}", i));
        controller->m_channel_id = i;
        m_controllers.push_back(controller);
      }

      m_clock_ratio = param<uint>("clock_ratio").required();

      register_stat(m_clk).name("memory_system_cycles");
      register_stat(s_num_read_requests).name("total_num_read_requests");
      register_stat(s_num_write_requests).name("total_num_write_requests");
      register_stat(s_num_other_requests).name("total_num_other_requests");

      // Per-request channel trace: set RAMULATOR2_TRACE_CHANNEL=<partition_id> to enable.
      // Each accel-sim partition creates a single-channel Ramulator2 instance, so the
      // internal channel_id is always 0. We use RAMULATOR2_THIS_PARTITION (set by
      // ramulator_dram.cc) to determine if THIS instance is the one to trace.
      const char* env = std::getenv("RAMULATOR2_TRACE_CHANNEL");
      const char* part_env = std::getenv("RAMULATOR2_THIS_PARTITION");
      if (env && part_env) {
        m_trace_channel = std::atoi(env);
        int this_partition = std::atoi(part_env);
        if (m_trace_channel >= 0 && this_partition == m_trace_channel) {
          m_trace_file = std::fopen("ramulator2_channel_trace.csv", "w");
          if (m_trace_file) {
            std::fprintf(m_trace_file, "cycle,addr,channel,pch,bg,bank,row,col,type\n");
            std::fflush(m_trace_file);
            std::fprintf(stdout, "RAMULATOR2_TRACE: Tracing partition %d to ramulator2_channel_trace.csv\n",
                         m_trace_channel);
          }
        }
      }
    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override { }

    bool send(Request req) override {
      m_addr_mapper->apply(req);
      int channel_id = req.addr_vec[0];
      bool is_success = m_controllers[channel_id]->send(req);

      if (is_success) {
        switch (req.type_id) {
          case Request::Type::Read: {
            s_num_read_requests++;
            break;
          }
          case Request::Type::Write: {
            s_num_write_requests++;
            break;
          }
          default: {
            s_num_other_requests++;
            break;
          }
        }

        // Log per-request trace (only the selected partition's instance has m_trace_file open)
        if (m_trace_file) {
          // addr_vec: [0]=channel [1]=pch [2]=bg [3]=bank [4]=row [5]=col
          std::fprintf(m_trace_file, "%llu,0x%llx,%d,%d,%d,%d,%d,%d,%s\n",
                       (unsigned long long)m_clk,
                       (unsigned long long)req.addr,
                       req.addr_vec[0], req.addr_vec[1], req.addr_vec[2],
                       req.addr_vec[3], req.addr_vec[4], req.addr_vec[5],
                       req.type_id == Request::Type::Read ? "RD" : "WR");
          if (++m_trace_count % 10000 == 0) {
            std::fflush(m_trace_file);
          }
        }
      }

      return is_success;
    };
    
    void tick() override {
      m_clk++;
      m_dram->tick();
      for (auto controller : m_controllers) {
        controller->tick();
      }
    };

    float get_tCK() override {
      return m_dram->m_timing_vals("tCK_ps") / 1000.0f;
    }

    ~GenericDRAMSystem() {
      if (m_trace_file) {
        std::fflush(m_trace_file);
        std::fclose(m_trace_file);
        m_trace_file = nullptr;
      }
    }

    // const SpecDef& get_supported_requests() override {
    //   return m_dram->m_requests;
    // };
};
  
}   // namespace 

