# Exclude power_interface.cc if no power model
list(APPEND gpgpusim_SRC addrdec.cc
    dram.cc
    dram_sched.cc
    gpu-cache.cc
    gpu-misc.cc
    gpu-sim.cc
    hashing.cc
    histogram.cc
    icnt_wrapper.cc
    l2cache.cc
    lhb.cc
    local_interconnect.cc
    mem_fetch.cc
    mem_latency_stat.cc
    power_interface.cc
    power_stat.cc
    ramulator_dram.cc
    scoreboard.cc
    shader.cc
    stack.cc
    stat-tool.cc
    traffic_breakdown.cc
    visualizer.cc)
if(NOT GPGPUSIM_USE_POWER_MODEL)
    list(REMOVE_ITEM ${gpgpusim_SRC} power_interface.cc)
endif()

# Create libgpgpusim.a
add_library(gpgpusim STATIC ${gpgpusim_SRC})
target_include_directories(gpgpusim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(gpgpusim PUBLIC ${CUDAToolkit_INCLUDE_DIRS})

if(GPGPUSIM_USE_POWER_MODEL)
target_compile_definitions(gpgpusim PRIVATE GPGPUSIM_POWER_MODEL)
target_include_directories(gpgpusim PRIVATE ${GPGPUSIM_POWER_MODEL})
endif()

# Ramulator2 integration
# Build the C++20 wrapper as a separate shared library
set(RAMULATOR2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../ramulator2" CACHE PATH "Path to Ramulator2 source tree")
get_filename_component(RAMULATOR2_ROOT "${RAMULATOR2_ROOT}" ABSOLUTE)

if(EXISTS "${RAMULATOR2_ROOT}/src/frontend/frontend.h")
    add_library(ramulator2_wrapper SHARED ramulator2_wrapper.cc)
    set_target_properties(ramulator2_wrapper PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(ramulator2_wrapper PRIVATE
        ${RAMULATOR2_ROOT}/src
        ${RAMULATOR2_ROOT}/ext/spdlog/include
        ${RAMULATOR2_ROOT}/ext/yaml-cpp/include
    )
    target_link_libraries(ramulator2_wrapper PRIVATE
        ${RAMULATOR2_ROOT}/libramulator.so
    )
    set_target_properties(ramulator2_wrapper PROPERTIES
        BUILD_RPATH "${RAMULATOR2_ROOT}"
        INSTALL_RPATH "${RAMULATOR2_ROOT}"
    )

    # gpgpusim links against the wrapper (for ramulator_dram.cc)
    target_link_libraries(gpgpusim PUBLIC ramulator2_wrapper)
    target_link_libraries(gpgpusim PUBLIC ${RAMULATOR2_ROOT}/libramulator.so)

    # Propagate Ramulator2 rpath to parent scope so final executables can find .so files
    set(RAMULATOR2_RPATH "${RAMULATOR2_ROOT}" PARENT_SCOPE)
    message(STATUS "Ramulator2 integration enabled (RAMULATOR2_ROOT=${RAMULATOR2_ROOT})")
else()
    message(WARNING "Ramulator2 not found at ${RAMULATOR2_ROOT}. Ramulator2 integration disabled.")
    message(WARNING "Set -DRAMULATOR2_ROOT=/path/to/ramulator2 to enable.")
endif()
