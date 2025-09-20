//
// Created by Yuan Gao on 04/06/2024.
//
#include "em.hpp"
#include <cmath>
#include <iostream>
#include <utility>
#include <fstream>
#include <vector>
#include <future>
#include <set>


namespace shrg::em {
 EM::EM(RuleVector &shrg_rules, std::vector<EdsGraph> &graphs, Context *context, double threshold)
    : EMBase(shrg_rules, graphs, context, threshold){
    prev_ll = 0.0;
    rule_dict = getRuleDict();
}

EM::EM(RuleVector &shrg_rules, std::vector<EdsGraph> &graphs, Context *context, double threshold, std::string dir) : EMBase(shrg_rules, graphs, context, threshold){
    prev_ll = 0.0;
    rule_dict = getRuleDict();
    output_dir = std::move(dir);
}

EM::EM(RuleVector &shrg_rules, std::vector<EdsGraph> &graphs, Context *context, double threshold, std::string dir, int timeout_seconds) : EMBase(shrg_rules, graphs, context, threshold){
    prev_ll = 0.0;
    rule_dict = getRuleDict();
    output_dir = std::move(dir);
    time_out_in_seconds = timeout_seconds;
}



double EM::computeInside(ChartItem *root){
    if(root->inside_visited_status == VISITED){
        return root->log_inside_prob;
    }

    ChartItem *ptr = root;
    double log_inside = ChartItem::log_zero;

    do{
        double curr_log_inside = ptr->rule_ptr->log_rule_weight;
//        assert(is_negative(curr_log_inside));
        curr_log_inside = sanitizeLogProb(curr_log_inside);

        double log_children = 0.0;
        for(ChartItem *child:ptr->children){
            log_children += computeInside(child);
        }
        log_children = sanitizeLogProb(log_children);

//        assert(is_negative(log_children));

        curr_log_inside += log_children;
        curr_log_inside = sanitizeLogProb(curr_log_inside);
//        assert(is_negative(curr_log_inside));

        log_inside = addLogs(log_inside, curr_log_inside);
        log_inside = sanitizeLogProb(log_inside);
        //        assert(is_negative(log_inside));
//        if(!is_negative(log_inside)){
//            std::cout << "?";
//        }

        ptr = ptr->next_ptr;
    }while(ptr != root);

    do{
        is_negative(log_inside);
        ptr->log_inside_prob = log_inside;
        ptr->inside_visited_status = VISITED;
        ptr = ptr->next_ptr;
    }while(ptr != root);

    return log_inside;
}

void EM::computeOutsideNode(ChartItem *root, NodeLevelPQ &pq){
    ChartItem *ptr = root;

    do{
        if(ptr->parents_sib.empty()){
            ptr = ptr->next_ptr;
            continue;
        }

        double log_outside = ChartItem::log_zero;

        for(ParentTup &parent_sib : ptr->parents_sib){
            ChartItem *parent = getParent(parent_sib);
            std::vector<ChartItem*> siblings = getSiblings(parent_sib);

            double curr_log_outside = parent->rule_ptr->log_rule_weight;
            assert(is_negative(curr_log_outside));
            curr_log_outside += parent->log_outside_prob;
            assert(is_negative(curr_log_outside));

            for(auto sib:siblings){
                curr_log_outside += sib->log_inside_prob;
                assert(is_negative(curr_log_outside));
            }

            log_outside = addLogs(log_outside, curr_log_outside);
            assert(is_negative(log_outside));
        }
        ptr->log_outside_prob = log_outside;
        ptr->outside_visited_status = VISITED;


        ptr = ptr->next_ptr;
    }while(ptr != root);

    double root_log_outside = root->log_outside_prob;

    do{
        if(ptr->outside_visited_status != VISITED){
            ptr->log_outside_prob = root_log_outside;
            ptr->outside_visited_status = VISITED;
        }

        for(ChartItem *child:ptr->children){
            pq.push(child);
        }

        ptr = ptr->next_ptr;
    }while(ptr != root);
}

void EM::computeOutside(ChartItem *root){
    NodeLevelPQ pq;
    ChartItem *ptr = root;

    do{
        ptr->log_outside_prob = 0.0;
        ptr = ptr->next_ptr;
    }while(ptr != root);

    pq.push(ptr);

    do{
        ChartItem *node = pq.top();
        computeOutsideNode(node, pq);
        pq.pop();
    }while(!pq.empty());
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

//void EM::run() {
//    std::cout << "Training Time~ \n";
//    clock_t t1,t2;
//    unsigned long training_size = graphs.size();
//    int iteration = 0;
//    ll = 0;
//    setInitialWeights(rule_dict);
//    std::vector<double> history[shrg_rules.size()];
//    std::vector<double> history_graph_ll[training_size];
//    for(int i = 0; i < shrg_rules.size(); i++){
//        history[i].push_back(shrg_rules[i]->log_rule_weight);
//    }
//    EM_EVALUATE eval = EM_EVALUATE(this);
//    EVALUATE_TREE tree_eval = EVALUATE_TREE(this);
//
//    std::vector<double> lls;
//    std::vector<double> bleus;
//    do{
//        prev_ll = ll;
//        ll = 0;
//        t1 = clock();
//        for(int i = 0; i < training_size; i++){
////            if(i % 200 == 0){
////                std::cout << i << "\n";
////            }
//            std::cout << i << "\n";
//            EdsGraph graph = graphs[i];
//            auto code = context->Parse(graph);
//            if(code == ParserError::kNone) {
//                ChartItem *root = context->parser->Result();
//                addParentPointerOptimized(root, 0);
//                addRulePointer(root);
//
//                double pw = computeInside(root);
//                computeOutside(root);
//                computeExpectedCount(root, pw);
//
////                ll = addLogs(ll, pw);
//                ll += pw;
//                history_graph_ll[i].push_back(pw);
//            }
//        }
//        updateEM();
//        for(int i = 0; i < shrg_rules.size(); i++){
//            history[i].push_back(shrg_rules[i]->log_rule_weight);
//        }
//        std::pair<double, double> p = eval.f1_and_bleu();
//        std::vector<std::string> sentences = eval.getSentences();
//        double bleu = eval.bleu();
//        bleus.push_back(bleu);
//        double tree_score = tree_eval.evaluateAll();
//        clearRuleCount();
//        t2 = clock();
//        double time_diff = (double)(t2 - t1)/CLOCKS_PER_SEC;
//        std::cout << "iteration: " << iteration << "\nlog likelihood: " << ll << ", bleu: " << p.first << ", f1: " << p.second;
//
//        std::cout << ", in " << time_diff << " seconds \n\n";
//        lls.push_back(ll);
//        writeStringsToFile(sentences, "~/Desktop/sentences_"+std::to_string
//                                          (iteration));
//        if(! (output_dir == "N")){
//            writeHistoryToDir(output_dir, history, shrg_rules.size());
//            writeGraphLLToDir(output_dir, history_graph_ll, training_size);
//            writeLLToDir(output_dir, lls, iteration);
//        }
//
//        iteration++;
//    }while(!converged());
//
//
//}

inline std::string to_string(ParserError error) {
    switch (error) {
    case ParserError::kNone:
        return "None";
    case ParserError::kNoResult:
        return "NoResult";
    case ParserError::kOutOfMemory:
        return "OutOfMemory";
    case ParserError::kTooLarge:
        return "TooLarge";
    case ParserError::kUnInitialized:
        return "UnInitialized";
    case ParserError::kUnknown:
        return "Unknown";
    default:
        return "Invalid";
    }
}

void EM::run() {
    std::cout << "Training Time~ \n";
    clock_t t1,t2;
    unsigned long training_size = graphs.size();
    int iteration = 0;
    ll = 0;
    setInitialWeights(rule_dict);
    std::vector<double> history[shrg_rules.size()];
    std::vector<double> history_graph_ll[training_size];
    for(int i = 0; i < shrg_rules.size(); i++){
        history[i].push_back(shrg_rules[i]->log_rule_weight);
    }

    std::vector<double> lls;
    std::vector<double> bleus;
    std::vector<double> f1s;
     std::vector<double> times;
    do{
        prev_ll = ll;
        ll = 0;
        t1 = clock();
        for(int i = 0; i < training_size; i++) {
            EdsGraph graph = graphs[i];
            if (i % 200 == 0)
                std::cout << i << std::endl;

            auto future = std::async(std::launch::async, [&]() {
                auto code = context->Parse(graph);
                if(code == ParserError::kNone) {
                    // std::cout << "Success" << std::endl;
                    ChartItem *root = context->parser->Result();
                    addParentPointerOptimized(root, 0);
                    addRulePointer(root);

                    double pw = computeInside(root);
                    computeOutside(root);
                    computeExpectedCount(root, pw);

                    return std::make_pair(true, pw);
                }
                return std::make_pair(false, 0.0);
            });
            if (future.wait_for(std::chrono::seconds(time_out_in_seconds)) == std::future_status::timeout) {
                std::cout << "Processing timed out for graph " << i << ", skipping to next\n";
                continue;
            }

            try {
                // Get the result
                auto [success, pw] = future.get();
                if (success) {
                    ll += pw;
                    history_graph_ll[i].push_back(pw);
                }
            } catch (const std::exception& e) {
                std::cout << "Error processing graph " << i << ": " << e.what() << std::endl;
            }
        }
        // for(int i = 0; i < training_size; i++) {
        //     EdsGraph graph = graphs[i];
        //     std::cout << i << std::endl;
        //
        //     // Create a shared_ptr to store the future so we can keep track of it
        //     auto future_ptr = std::make_shared<std::future<std::pair<bool, double>>>(
        //         std::async(std::launch::async, [&]() {
        //             auto code = context->Parse(graph);
        //             if(code == ParserError::kNone) {
        //                 ChartItem *root = context->parser->Result();
        //                 addParentPointerOptimized(root, 0);
        //                 addRulePointer(root);
        //                 double pw = computeInside(root);
        //                 computeOutside(root);
        //                 computeExpectedCount(root, pw);
        //                 return std::make_pair(true, pw);
        //             }
        //             return std::make_pair(false, 0.0);
        //         })
        //     );
        //
        //     // Check for timeout
        //     if (future_ptr->wait_for(std::chrono::seconds(time_out_in_seconds)) == std::future_status::timeout) {
        //         std::cout << "Processing timed out for graph " << i << ", skipping to next\n";
        //
        //         // Spawn a detached cleanup thread
        //         std::thread([future_ptr]() {
        //             try {
        //                 // Wait for the future to complete in the background
        //                 future_ptr->get();
        //             } catch (...) {
        //                 // Ignore any exceptions from the timed-out task
        //             }
        //         }).detach();
        //
        //         continue;
        //     }
        //
        //     try {
        //         // Get the result
        //         auto [success, pw] = future_ptr->get();
        //         if (success) {
        //             ll += pw;
        //             history_graph_ll[i].push_back(pw);
        //         }
        //     } catch (const std::exception& e) {
        //         std::cout << "Error processing graph " << i << ": " << e.what() << std::endl;
        //     }
        // }
        updateEM();
        for(int i = 0; i < shrg_rules.size(); i++){
            history[i].push_back(shrg_rules[i]->log_rule_weight);
        }

        clearRuleCount();
        t2 = clock();
        double time_diff = (double)(t2 - t1)/CLOCKS_PER_SEC;
        times.push_back(time_diff);

        std::cout << "iteration: " << iteration
                  << "\nlog likelihood: " << ll
                  << ", in " << time_diff << " seconds \n\n";

        lls.push_back(ll);

        if(!(output_dir == "N")){
            writeHistoryToDir(output_dir, history, shrg_rules.size());
            writeGraphLLToDir(output_dir, history_graph_ll, training_size);
            writeLLToDir(output_dir, lls, iteration);
            writeTimesToDir(output_dir, times, iteration);
        }

        iteration++;
    }while(!converged());
}

void EM::run_from_saved() {
    std::cout << "Training Time~ \n";
    clock_t t1,t2;
    unsigned long training_size = graphs.size();
    int iteration = 0;
    ll = 0;
    setInitialWeights(rule_dict);
    std::vector<double> history[shrg_rules.size()];
    std::vector<double> history_graph_ll[training_size];
    for(int i = 0; i < shrg_rules.size(); i++){
        history[i].push_back(shrg_rules[i]->log_rule_weight);
    }
//    EM_EVALUATE eval = EM_EVALUATE(this);

    std::vector<double> lls;
    std::vector<double> times;

    for(int i = 0; i < training_size; i++) {
        EdsGraph graph = graphs[i];
        auto code = context->Parse(graph);
        std::cout << to_string(code);
        if (code == ParserError::kNone) {
            ChartItem *root = context->parser->Result();
            addParentPointerOptimized(root, 0);
            addRulePointer(root);
            forests.push_back(root);
            lemmas.push_back(graph.lemma_sequence);
        }
    }

    do{
        prev_ll = ll;
        ll = 0;
        t1 = clock();
        for(int i = 0; i < forests.size(); i++){
//            if(i %200 == 0){
//                std::cout << i << "\n";
//            }
            std::cout << i << "\n";
            ChartItem *root = forests[i];
            double pw = computeInside(root);
            computeOutside(root);
            computeExpectedCount(root, pw);

            std::cout << "bababa";
            std::cout << pw;

            ll += pw;
            history_graph_ll[i].push_back(pw);
        }
        updateEM();
        for(int i = 0; i < shrg_rules.size(); i++){
            history[i].push_back(shrg_rules[i]->log_rule_weight);
        }

//        auto metrics = eval.evaluateAll_fromSaved_noTree();
//        bleus.push_back(metrics.bleu);
        clearRuleCount();
        t2 = clock();
        double time_diff = (double)(t2 - t1)/CLOCKS_PER_SEC;
        times.push_back(time_diff);

        std::cout << "iteration: " << iteration
                  << "\nlog likelihood: " << ll
//                  << ", bleu: " << metrics.bleu
//                  << ", f1: " << metrics.f1
                  << ", in " << time_diff << " seconds \n\n";

        lls.push_back(ll);
//        writeStringsToFile(metrics.generated_sentences,
//                           output_dir + "sentences_" + std::to_string(iteration));

        if(!(output_dir == "N")){
            writeHistoryToDir(output_dir, history, shrg_rules.size());
            writeGraphLLToDir(output_dir, history_graph_ll, training_size);
            writeLLToDir(output_dir, lls, iteration);
            writeTimesToDir(output_dir, times, iteration);
        }

        iteration++;
    }while(!converged());
}

// Add helper function for writing tree scores
void EM::writeTreeScoresToDir(const std::string& filename,
                              const std::vector<double>& scores) {
    std::ofstream outFile(filename);
    if (!outFile) {
        std::cerr << "Error: Could not open file " << filename << " for writing." << std::endl;
        return;
    }
    for (double score : scores) {
        outFile << score << std::endl;
    }
    outFile.close();
}

bool EM::converged() const {
    return std::abs(ll - prev_ll) <= threshold;
}

void EM::computeExpectedCount(ChartItem *root, double pw) {
    if(root->count_visited_status == VISITED){
        return ;
    }
    ChartItem *ptr = root;

    do{
        double curr_log_count = ptr->rule_ptr->log_rule_weight;
//        assert(is_negative(curr_log_count));

        curr_log_count += ptr->log_outside_prob;
        curr_log_count -= pw;

        for(ChartItem *child:ptr->children){
            curr_log_count += child->log_inside_prob;
        }

        ptr->log_sent_rule_count = curr_log_count;
        ptr->rule_ptr->log_count = addLogs(ptr->rule_ptr->log_count, curr_log_count);

        ptr->count_visited_status = VISITED;
        for(ChartItem *child:ptr->children){
            computeExpectedCount(child, pw);
        }
        ptr = ptr->next_ptr;
    }while(ptr != root);
}



void EM::updateEM() {
    LabelCount total_count;
    LabelToRule::iterator it;

    for(it = rule_dict.begin(); it != rule_dict.end(); it++) {
        RuleVector v = it->second;
        double log_total_count = ChartItem::log_zero;
        for (auto rule : v) {
            log_total_count = addLogs(log_total_count, rule->log_count);
            if(!is_normal_count(log_total_count)){
                std::cout << "count";
            }
//            assert(is_normal_count(log_total_count));
        }
        total_count[it->first] = log_total_count;
    }
    max_change = 0.0;
    for(int i = 0; i < shrg_rules.size(); i++) {
        auto rule = shrg_rules[i];
        LabelHash l = rule->label_hash;
        double new_phi;

        // special case 1: the rule doesn't appear
        if (rule->log_count == ChartItem::log_zero) {
            // if the rule is the only one with the label
            if (rule_dict[l].size() == 1) {
                new_phi = 0.0;
            } else {
                new_phi = ChartItem::log_zero;
            }
        } else {
            new_phi = rule->log_count - total_count[l];
//            assert(is_negative(new_phi));
        }
        double change = abs(rule->log_rule_weight - new_phi);
        if(change > max_change){
            max_change = change;
            max_change_ind = i;
        }
        rule->log_rule_weight = new_phi;
    }
}

LabelToRule EM::getRuleDict(){
    LabelToRule dict;
    for(auto rule:shrg_rules){
        dict[rule->label_hash].push_back(rule);
    }

    //remove duplicates
    LabelToRule::iterator it;
    for(it = dict.begin(); it != dict.end(); it++){
        std::set<SHRG*>s(it->second.begin(), it->second.end());
        dict[it->first] = RuleVector(s.begin(), s.end());
    }
    return dict;
}

} // namespace shrg::em
