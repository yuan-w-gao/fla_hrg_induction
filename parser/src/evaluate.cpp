//
// Created by Yuan Gao on 09/12/2024.
//
//#include "em_framework/metrics.hpp"
#include "manager.hpp"
//#include <__filesystem/directory_iterator.h>

#include <fstream>
#include "manager.hpp"
#include <random>
#include "em_framework/find_derivations.hpp"
#include "em_framework/em.hpp"

using namespace shrg;
std::vector<std::vector<double>> LoadProbabilities(const std::string &prob_file){
    std::cout << "Loading probs from :" << prob_file << std::endl;
    std::vector<std::vector<double>> rule_probs;
    std::ifstream file(prob_file);
    std::string line;
    while(std::getline(file, line)){
        std::stringstream ss(line);
        std::string item;
        std::vector<double> probs;

        std::getline(ss, item, ',');
        while(std::getline(ss, item, ',')){
            probs.push_back(std::stod(item));
        }

        rule_probs.push_back(probs);
    }
    return rule_probs;
}

float FindBestDerivation(Generator *generator, ChartItem *root_ptr) {
    if (root_ptr->status == VISITED)
        return root_ptr->score;

    float log_sum_scores = 0;
    ChartItem *ptr = root_ptr;
    do {
        log_sum_scores += std::exp(ptr->score);
        ptr = ptr->next_ptr;
    } while (ptr != root_ptr);
    log_sum_scores = std::log(log_sum_scores);

    float max_score = -std::numeric_limits<float>::infinity();
    ChartItem *max_subgraph_ptr = root_ptr;

    ptr = root_ptr;
    do {
        float current_score = ptr->score - log_sum_scores;

        const SHRG *grammar_ptr = ptr->attrs_ptr->grammar_ptr;
        for (auto edge_ptr : grammar_ptr->nonterminal_edges)
            current_score +=
                FindBestDerivation(generator, generator->FindChartItemByEdge(ptr, edge_ptr));

        if (max_score < current_score) {
            max_score = current_score;
            max_subgraph_ptr = ptr;
        }

        ptr = ptr->next_ptr;
    } while (ptr != root_ptr);

    if (max_subgraph_ptr != root_ptr)
        root_ptr->Swap(*max_subgraph_ptr);

    root_ptr->status = VISITED;
    root_ptr->score = max_score;
    return root_ptr->score;
}

float FindBestDerivationWeight(ChartItem *root_ptr, Generator *generator) {
    if (root_ptr->status == VISITED)
        return root_ptr->score;

    ChartItem *ptr = root_ptr;

    double max_weight = -std::numeric_limits<double>::infinity();
    ChartItem *max_subgraph_ptr = root_ptr;

    ptr = root_ptr;
    do {
        double current_weight = ptr->attrs_ptr->grammar_ptr->log_rule_weight;

        const SHRG *grammar_ptr = ptr->attrs_ptr->grammar_ptr;
        for (auto edge_ptr : grammar_ptr->nonterminal_edges)
            current_weight +=
                FindBestDerivationWeight(generator->FindChartItemByEdge(ptr, edge_ptr), generator);

        if (max_weight < current_weight) {
            max_weight = current_weight;
            max_subgraph_ptr = ptr;
        }

        ptr = ptr->next_ptr;
    } while (ptr != root_ptr);

    if (max_subgraph_ptr != root_ptr)
        root_ptr->Swap(*max_subgraph_ptr);

    root_ptr->status = VISITED;
    root_ptr->score = max_weight;
    return root_ptr->score;
}
//
// void SampleDerivationRule(ChartItem *root_ptr, Generator *generator, std::mt19937& rng) {
//     if (root_ptr->status == VISITED)
//         return ;
//
//
//     // Count number of rules
//     int num_rules = 0;
//     ChartItem *ptr = root_ptr;
//     do {
//         num_rules++;
//         ptr = ptr->next_ptr;
//     } while (ptr != root_ptr);
//
//     // Random index
//     std::uniform_int_distribution<int> dist(0, num_rules - 1);
//     int random_idx = dist(rng);
//
//     // Get rule at random index
//     ptr = root_ptr;
//     for(int i = 0; i < random_idx; i++)
//         ptr = ptr->next_ptr;
//
//
//     const SHRG *grammar_ptr = ptr->attrs_ptr->grammar_ptr;
//     for (auto edge_ptr : grammar_ptr->nonterminal_edges) {
//         SampleDerivationRule(generator->FindChartItemByEdge(ptr, edge_ptr), generator, rng);
//     }
//
//     if (ptr != root_ptr) {
//         root_ptr->Swap(*ptr);
//     }
//
//     return ;
// }

#include <fstream>
#include <string>
#include <map>
#include <sstream>

// Write a single EdgeSet to string in a readable format
std::string EdgeSetToString(const EdgeSet& edge_set) {
    std::string result = "";
    for (size_t i = 0; i < MAX_GRAPH_EDGE_COUNT; ++i) {
        result += edge_set[i] ? '1' : '0';
    }
    return result;
}

// Parse a string back to EdgeSet
EdgeSet StringToEdgeSet(const std::string& str) {
    EdgeSet edge_set;
    for (size_t i = 0; i < str.length() && i < MAX_GRAPH_EDGE_COUNT; ++i) {
        if (str[i] == '1') {
            edge_set.set(i);
        }
    }
    return edge_set;
}

// Write the map to a file
void WriteDerivationInfoMap(const std::map<std::string, DerivationInfo>& deriv_map, const std::string& filename) {
    std::ofstream out_file(filename);
    if (!out_file.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + filename);
    }

    for (const auto& [graph_id, info] : deriv_map) {
        // Write graph ID
        out_file << "Graph_ID: " << graph_id << "\n";

        // Write rule indices
        out_file << "Rule_Indices:";
        for (const auto& idx : info.rule_indices) {
            out_file << " " << idx;
        }
        out_file << "\n";

        // Write edge sets
        out_file << "Edge_Sets:";
        for (const auto& edge_set : info.edge_sets) {
            out_file << " " << EdgeSetToString(edge_set);
        }
        out_file << "\n\n";
    }

    out_file.close();
}

// Read the map from a file
std::map<int, DerivationInfo> ReadDerivationInfoMap(const std::string& filename) {
    std::map<int, DerivationInfo> result;
    std::ifstream in_file(filename);
    if (!in_file.is_open()) {
        throw std::runtime_error("Cannot open file for reading: " + filename);
    }

    std::string line;
    int current_graph_id = -1;
    DerivationInfo current_info;

    while (std::getline(in_file, line)) {
        if (line.empty()) {
            if (current_graph_id != -1) {
                result[current_graph_id] = current_info;
                current_graph_id = -1;
                current_info = DerivationInfo();
            }
            continue;
        }

        std::istringstream iss(line);
        std::string prefix;
        iss >> prefix;

        if (prefix == "Graph_ID:") {
            iss >> current_graph_id;
        }
        else if (prefix == "Rule_Indices:") {
            int index;
            while (iss >> index) {
                current_info.rule_indices.push_back(index);
            }
        }
        else if (prefix == "Edge_Sets:") {
            std::string edge_set_str;
            while (iss >> edge_set_str) {
                current_info.edge_sets.push_back(StringToEdgeSet(edge_set_str));
            }
        }
    }

    // Handle the last entry if exists
    if (current_graph_id != -1) {
        result[current_graph_id] = current_info;
    }

    in_file.close();
    return result;
}


void writeStringsToFile(const std::vector<std::string>& strings, const std::string& filename) {
    std::ofstream outFile(filename); // Open the file for writing

    if (!outFile) { // Check if the file was opened successfully
        std::cerr << "Error: Could not open the file " << filename << " for writing." << std::endl;
        return;
    }

    for (const auto& str : strings) { // Iterate over the vector of strings
        outFile << str << std::endl; // Write each string followed by a newline
    }

    outFile.close(); // Close the file
}
ChartItem* SampleDerivationTree(ChartItem* root_ptr, std::mt19937& gen) {
    if (root_ptr->em_greedy_score == VISITED)
        return root_ptr;

    ChartItem* ptr = root_ptr;
    std::vector<ChartItem*> choices;

    // Collect all possible choices
    do {
        choices.push_back(ptr);
        ptr = ptr->next_ptr;
    } while (ptr != root_ptr);

    // Uniformly sample one choice
    std::uniform_int_distribution<> dist(0, choices.size() - 1);
    int chosen_idx = dist(gen);
    ChartItem* chosen_ptr = choices[chosen_idx];

    // If we chose a different rule than the root, swap it to the root
    if (chosen_ptr != root_ptr) {
        root_ptr->Swap(*chosen_ptr);
    }

    // Recursively sample children
    for (auto child : root_ptr->children) {
        SampleDerivationTree(child, gen);
    }

    root_ptr->em_greedy_score = VISITED;
    return root_ptr;
}

int main(int argc, char* argv[]) {
    auto *manager = &Manager::manager;
    manager->Allocate(1);
    if (argc < 2){
        std::cout << "wrrrrrong";
        return 1;
    }

    manager->LoadGrammars(argv[2]);
    manager->LoadGraphs(argv[3]);
    auto &context = manager->contexts[0];
    context->Init(argv[1], false, 100);
    std::string outDir = argv[4];

    std::vector<std::vector<double>> probs = LoadProbabilities(argv[5]);
    std::vector<SHRG *> shrg_rules = manager->shrg_rules;

    bool equals = probs.size() == shrg_rules.size();

    std::cout << argv[1] << "prob_size: " << probs.size() << "; rule_size: " << shrg_rules.size() << std::endl;

    int num_iteration = probs[0].size() - 1;

    for(size_t i = 0; i < shrg_rules.size(); i++){
        auto rule = shrg_rules[i];
        rule->log_rule_weight = probs[i][num_iteration];
    }
    std::vector<std::string> sentences;
    std::vector<std::string> baselines;
    // std::vector<std::string> first_iter;
    Generator *generator = context->parser->GetGenerator();
    std::vector<std::string> refs;
    std::vector<std::string> oracles;
    std::vector<std::string> originals;
    std::map<std::string, DerivationInfo> em_map, oracle_map;

    std::random_device rd;
    std::mt19937 rng(rd());
    //    for( auto &graph:manager->edsgraphs){
    //     auto code = context->parser->Parse(graph);
    //     if(code == ParserError::kNone) {
    //         ChartItem *root = context->parser->Result();
    //         DerivationInfo em = ExtractRuleIndicesAndEdges_EMGreedy(root);
    //         DerivationInfo count = ExtractRuleIndicesAndEdges_CountGreedy(root);
    //         em_map[graph.sentence_id] = em;
    //         oracle_map[graph.sentence_id] = count;
    //     }
    // }
    //    WriteDerivationInfoMap(em_map,outDir+"em_edges.txt" );
    //    WriteDerivationInfoMap(oracle_map, outDir+"oracle_edges.txt");
    //    }
    shrg::em::EM model = shrg::em::EM(shrg_rules, manager->edsgraphs, context, 30, argv[4], 5);
    for( auto &graph:manager->edsgraphs){
        auto code = context->parser->Parse(graph);
        if(code == ParserError::kNone){
            ChartItem *root = context->parser->Result();
            model.addParentPointerOptimized(root, 0);
            model.addRulePointer(root);
            SampleDerivationTree(root, rng);

            Derivation deriv_base, deriv_em, deriv_or;
            std::string base, em, oracle;
            generator->Generate(root, deriv_base, base);
            baselines.push_back(base);

            FindBestDerivationWeight(root, generator);
            generator->Generate(root, deriv_em, em);
            sentences.push_back(em);

            FindBestDerivation(generator, root);
            generator->Generate(root, deriv_or, oracle);
            oracles.push_back(oracle);
        }
    }

 // for( auto &graph:manager->edsgraphs){
 //     auto code = context->parser->Parse(graph);
 //     if(code == ParserError::kNone){
 //         ChartItem *root = context->parser->Result();
 //         FindBestDerivationWeight(root, generator);
 //         Derivation deriv;
 //         std::string base;
 //         generator->Generate(root, deriv, base);
 //         sentences.push_back(base);
 //     }
 // }


    // std::cout << "num equals: " << num_equals << std::endl;
    std::cout << "num sentences generated: " << baselines.size() << std::endl;
    writeStringsToFile(oracles, outDir+"oracle_2.txt");
    // writeStringsToFile(refs, outDir+"reference_sentences.txt");
    writeStringsToFile(sentences, outDir+"em_2.txt");
    writeStringsToFile(baselines, outDir+"baselines_2.txt");
    // writeStringsToFile(originals, outDir+"original_sentences.txt");

    return 0;
}
