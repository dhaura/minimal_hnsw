# The index as a library, and its two drivers:
#   sparse_hnsw_demo   one build, one search point (main.cpp)
#   sparse_hnsw_sweep  one build, then a sweep over ef, beta, seeds, stop rules and layouts (sweep_main.cpp)
add_library(sparse_hnsw_lib sparse_hnsw.cpp sparse_hnsw.h)
add_executable(sparse_hnsw_demo main.cpp)
add_executable(sparse_hnsw_sweep sweep_main.cpp)
target_link_libraries(sparse_hnsw_demo sparse_hnsw_lib)
target_link_libraries(sparse_hnsw_sweep sparse_hnsw_lib)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(sparse_hnsw_lib PUBLIC OpenMP::OpenMP_CXX)
    target_link_libraries(sparse_hnsw_demo OpenMP::OpenMP_CXX)
    target_link_libraries(sparse_hnsw_sweep OpenMP::OpenMP_CXX)
endif()

# ---- Baselines (drivers in baselines/; their source repos stay out of git) ----
# grassRMA: header-only, built only when baselines/fetch_baselines.sh has cloned it to sparse/GrassRMA.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/GrassRMA/hnswlib/hnswlib.h)
    add_executable(grassRMA_demo baselines/grassRMA_main.cpp)
    target_include_directories(grassRMA_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(OpenMP_CXX_FOUND)
        target_link_libraries(grassRMA_demo OpenMP::OpenMP_CXX)
    endif()
    set_target_properties(grassRMA_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
else()
    message(STATUS "GrassRMA not cloned under sparse/GrassRMA: skipping grassRMA_demo")
endif()

# ---- Optional SINDI (vsag) benchmark ----
# Needs a prebuilt vsag shared library. One-time setup (own toolchain, gcc):
#   cmake -S vsag -Bvsag/build-release -DCMAKE_BUILD_TYPE=Release \
#         -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
#         -DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF -DENABLE_TOOLS=OFF \
#         -DCMAKE_INSTALL_PREFIX=$PWD/vsag/install
#   cmake --build vsag/build-release --parallel 16
#   cmake --install vsag/build-release
find_library(VSAG_LIBRARY NAMES vsag
    HINTS ${CMAKE_CURRENT_SOURCE_DIR}/vsag/install-znver3/lib
          ${CMAKE_CURRENT_SOURCE_DIR}/vsag/install-znver3/lib64
          ${CMAKE_CURRENT_SOURCE_DIR}/vsag/install/lib
          ${CMAKE_CURRENT_SOURCE_DIR}/vsag/install/lib64
    NO_DEFAULT_PATH)
find_path(VSAG_INCLUDE_DIR NAMES vsag/vsag.h
    HINTS ${CMAKE_CURRENT_SOURCE_DIR}/vsag/install-znver3/include
          ${CMAKE_CURRENT_SOURCE_DIR}/vsag/install/include
    NO_DEFAULT_PATH)
if(VSAG_LIBRARY AND VSAG_INCLUDE_DIR)
    add_executable(sindi_demo baselines/sindi_main.cpp)
    add_executable(sindi_sweep baselines/sindi_sweep_main.cpp)
    get_filename_component(VSAG_LIBRARY_DIR ${VSAG_LIBRARY} DIRECTORY)
    foreach(tgt sindi_demo sindi_sweep)
        target_include_directories(${tgt} PRIVATE ${VSAG_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(${tgt} ${VSAG_LIBRARY})
        if(OpenMP_CXX_FOUND)
            target_link_libraries(${tgt} OpenMP::OpenMP_CXX)
        endif()
        set_target_properties(${tgt} PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED ON
            BUILD_RPATH ${VSAG_LIBRARY_DIR}
            INSTALL_RPATH ${VSAG_LIBRARY_DIR}
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    endforeach()
    message(STATUS "vsag found: building sindi_demo and sindi_sweep")
else()
    message(STATUS "vsag not installed under sparse/vsag/install: skipping sindi_demo")
endif()

# ---- Measurement tools behind the experiment figures ----
# Each instrumented target compiles its own copy of sparse_hnsw.cpp with a flag, so the plain library pays nothing.
#   bench_distance             distance kernels alone on random rows (fig_kernels)
#   sparse_profile             SPARSE_HNSW_PROFILE: call/byte counters and distance record/replay (fig_time_split)
#   sparse_hnsw_sweep_outcome  SPARSE_HNSW_OUTCOME: the sweep, plus what happens to every scored layer-0 neighbor,
#                              written to <csv>.outcome.csv (fig_motivation)
add_executable(bench_distance profiling/bench_distance.cpp)
add_executable(sparse_profile profiling/profile_search.cpp sparse_hnsw.cpp)
target_compile_definitions(sparse_profile PRIVATE SPARSE_HNSW_PROFILE)
add_executable(sparse_hnsw_sweep_outcome sweep_main.cpp sparse_hnsw.cpp)
target_compile_definitions(sparse_hnsw_sweep_outcome PRIVATE SPARSE_HNSW_OUTCOME)

foreach(tgt bench_distance sparse_profile sparse_hnsw_sweep_outcome)
    target_include_directories(${tgt} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    # -gdwarf-4, not plain -g: GCC 13 defaults to DWARF 5, which the RHEL 8
    # binutils `as` on Grace rejects with "unrecognized option '--gdwarf-5'".
    target_compile_options(${tgt} PRIVATE -O3 -gdwarf-4 -fno-omit-frame-pointer)
    set_target_properties(${tgt} PROPERTIES
        CXX_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(${tgt} OpenMP::OpenMP_CXX)
    endif()
endforeach()

# ---- Perf-friendly build option ----
option(ENABLE_PERF "Build with perf-friendly flags (symbols + frame pointers)" OFF)

if(ENABLE_PERF)
    set(_perf_targets sparse_hnsw_lib sparse_hnsw_demo)
    if(TARGET grassRMA_demo)
        list(APPEND _perf_targets grassRMA_demo)
    endif()
    foreach(tgt ${_perf_targets})
        # Keep debug symbols even in Release; good stacks for perf.
        # -gdwarf-4 for the same binutils reason as the profiling targets above.
        target_compile_options(${tgt} PRIVATE -gdwarf-4 -fno-omit-frame-pointer)
        target_link_options(${tgt} PRIVATE -gdwarf-4)
    endforeach()

endif()

set_target_properties(sparse_hnsw_demo sparse_hnsw_sweep PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
