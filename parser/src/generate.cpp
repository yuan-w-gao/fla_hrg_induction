//
// Created by Yuan Gao on 11/2/22.
//
#include "manager.hpp"

// #include "python/inside_outside.hpp"
// #include "graph_parser/synchronous_hyperedge_replacement_grammar.hpp"
#include "em_framework/em_base.hpp"
#include "em_framework/em.hpp"
// // #include "em_framework/em_hmm.hpp"
// #include "python/find_best_derivation.cpp"
// #include "test.cpp"
// #include "em_framework/em_evaluate/eval_deriv.hpp"
// #include "em_framework/em_utils.hpp"
// #include "em_framework/variational_inference.hpp"

#include <set>
#include <iostream>
#include <map>
#include <chrono>
#include <random>

using namespace shrg;


int main(int argc, char *argv[]) {
    clock_t t1,t2, t3, t4;

    auto *manager = &Manager::manager;
    manager->Allocate(1);
    if (argc < 4) {
        LOG_ERROR("Usage: generate <parser_type> <grammar_path> <graph_path>");
        return 1;
    }

    manager->LoadGrammars(argv[2]);
    manager->LoadGraphs(argv[3]);
    auto &context = manager->contexts[0];
    context->Init(argv[1], false , 100 );


    auto graphs = manager->edsgraphs;
    std::vector<SHRG *>shrg_rules = manager->shrg_rules;
    shrg::em::EM model = shrg::em::EM(shrg_rules, graphs, context, 10, argv[4], 5);
    model.run();

    return 0;
}
