#cmake_minimum_required(VERSION 2.8)
cmake_minimum_required(VERSION 3.16)
set(CMAKE_DISABLE_SOURCE_CHANGES ON)
set(CMAKE_DISABLE_IN_SOURCE_BUILD ON)
SET(CMAKE_BUILD_TYPE Debug)

project(shrg_graph_parser)

add_definitions(
    -D_GLIBCXX_USE_CXX11_ABI=0
    -DBOOST_NO_CXX98_FUNCTION_BASE
    -DBOOST_ALLOW_DEPRECATED_HEADERS
    -DBOOST_NO_CXX11_TEMPLATE_ALIASES
)

# Also add this compiler flag
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -include functional")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -I/opt/homebrew/Cellar/python@3.11/3.11.4_1/Frameworks/Python.framework/Headers")


option(ENABLE_PROFILING "Enable gprof" OFF)
option(ENABLE_PARSER_CHECK "Enable parser check" OFF)
option(USE_SYSTEM_BOOST "Use system FindBoost.cmake" OFF)
option(USE_PYTHON "Compile python interface with pybind11" OFF)

if(ENABLE_PROFILING)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pg")
endif()

if(ENABLE_PARSER_CHECK)
  add_definitions( -DSHRG_PARSER_CHECK )
endif()

#find_package(Python 3 COMPONENTS Interpreter Development REQUIRED)
#find_package(PythonInterp 3.8 REQUIRED)
#find_package(PythonLibs 3.8 REQUIRED)
#include_directories($ENV{HOME}/python-3.8/include/python3.8)
#link_directories($ENV{HOME}/python-3.8/lib)
#set(PYTHON_MAJOR $ENV{Python_VERSION_MAJOR})
#set(PYTHON_MINOR $ENV{Python_VERSION_MINOR})
#set(PYTHONLIBS_VERSION_STRING ${Python_VERSION})
#set(PYTHON_INCLUDE_DIR ${Python_INCLUDE_DIRS})
#set(PYTHON_LIBRARIES ${Python_LIBRARIES})
#message("Apple - Using Python:${Python_VERSION_MAJOR} - Libraries:${PYTHON_LIBRARIES} - IncludeDirs: ${PYTHON_INCLUDE_DIR}")

if(USE_SYSTEM_BOOST)
  find_package(Boost REQUIRED)
  message(STATUS "Boost_INCLUDE_DIRS = ${Boost_INCLUDE_DIRS}")

  include_directories(${Boost_INCLUDE_DIRS})
else()
  message(STATUS "Boost_INCLUDE_DIRS = ${PROJECT_SOURCE_DIR}/third-party/")

  include_directories(${PROJECT_SOURCE_DIR}/third-party/)
endif()

include_directories(
        ${Boost_INCLUDE_DIRS}
        ${PROJECT_SOURCE_DIR}/third-party/sparsehash-c11
        ${PROJECT_SOURCE_DIR}/third-party/sparsehash-c11/sparsehash)
include_directories(/Library/Developer/CommandLineTools/usr/include/c++/v1)




file(GLOB SOURCE_FILES "src/graph_parser/*.cpp")
add_library(shrg STATIC "src/include/bleu.cpp" ${SOURCE_FILES})

#add_executable(shrg_parser "src/shrg_parser.cpp" "src/manager.cpp")

set_target_properties(shrg PROPERTIES POSITION_INDEPENDENT_CODE TRUE)
#target_link_libraries(shrg_parser PRIVATE shrg)

add_executable(generate "src/generate.cpp" "src/manager.cpp"
        src/em_framework/em_base.hpp
        src/em_framework/em.hpp
        src/em_framework/em_base.cpp
        src/em_framework/em.cpp
        src/em_framework/em_utils.hpp
        src/em_framework/em_utils.cpp
        src/em_framework/em_debug.hpp
        src/em_framework/em_debug.cpp
        src/em_framework/em_viterbi.hpp
        src/em_framework/em_viterbi.cpp
        src/em_framework/em_evaluate/evaluate_tree.cpp
        src/em_framework/em_evaluate/evaluate_tree.hpp
        src/em_framework/find_derivations.hpp
        src/em_framework/find_derivations.cpp
        src/em_framework/em_evaluate/eval_deriv.hpp
        src/em_framework/em_evaluate/eval_deriv.cpp
        src/em_framework/em_batch.hpp
        src/em_framework/em_batch.cpp
        src/em_framework/em_online.hpp
        src/em_framework/em_online.cpp
        src/em_framework/variational_inference.hpp
        src/em_framework/variational_inference.cpp
)
target_link_libraries(generate PRIVATE shrg)

add_custom_target(pyshrg_stubs
        "stubgen" "-o" "typings" "-m" "pyshrg"
        DEPENDS pyshrg
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )
add_executable(evaluate src/evaluate.cpp
src/manager.cpp
        src/em_framework/find_derivations.hpp
        src/em_framework/em_base.hpp
        src/em_framework/em.hpp
        src/em_framework/em_base.cpp
        src/em_framework/em.cpp
        src/em_framework/em_utils.hpp
        src/em_framework/em_utils.cpp
        )
target_link_libraries(evaluate PRIVATE shrg)


add_executable(run_em_viterbi "src/run_em_viterbi.cpp" "src/manager.cpp"
        src/em_framework/em_base.hpp
        src/em_framework/em_base.cpp
        src/em_framework/em_utils.hpp
        src/em_framework/em_utils.cpp
        src/em_framework/em_viterbi.hpp
        src/em_framework/em_viterbi.cpp
        src/em_framework/em_evaluate/evaluate_tree.cpp
        src/em_framework/em_evaluate/evaluate_tree.hpp
        src/em_framework/find_derivations.hpp
        src/em_framework/find_derivations.cpp
        src/em_framework/em_evaluate/eval_deriv.hpp
        src/em_framework/em_evaluate/eval_deriv.cpp
)
target_link_libraries(run_em_viterbi PRIVATE shrg)
add_executable(run_batch_em "src/run_batch_em.cpp" "src/manager.cpp"
        src/em_framework/em_base.hpp
        src/em_framework/em_base.cpp
        src/em_framework/em_utils.hpp
        src/em_framework/em_utils.cpp
        src/em_framework/em_batch.cpp
        src/em_framework/em_batch.cpp
        src/em_framework/em_evaluate/evaluate_tree.cpp
        src/em_framework/em_evaluate/evaluate_tree.hpp
        src/em_framework/find_derivations.hpp
        src/em_framework/find_derivations.cpp
        src/em_framework/em_evaluate/eval_deriv.hpp
        src/em_framework/em_evaluate/eval_deriv.cpp
)
target_link_libraries(run_batch_em PRIVATE shrg)

add_executable(run_online_em "src/run_online_em.cpp" "src/manager.cpp"
        src/em_framework/em_base.hpp
        src/em_framework/em_base.cpp
        src/em_framework/em_utils.hpp
        src/em_framework/em_utils.cpp
        src/em_framework/em_online.cpp
        src/em_framework/em_online.cpp
        src/em_framework/em_evaluate/evaluate_tree.cpp
        src/em_framework/em_evaluate/evaluate_tree.hpp
        src/em_framework/find_derivations.hpp
        src/em_framework/find_derivations.cpp
        src/em_framework/em_evaluate/eval_deriv.hpp
        src/em_framework/em_evaluate/eval_deriv.cpp
)
target_link_libraries(run_online_em PRIVATE shrg)
add_executable(add_original_sentences src/get_original_sentences.cpp src/manager.cpp)
target_link_libraries(add_original_sentences PRIVATE shrg)
add_executable(get_lemma_sentences src/get_lemma_sentences.cpp src/manager.cpp)
target_link_libraries(get_lemma_sentences PRIVATE shrg)