//
// Created by Yuan Gao on 06/12/2024.
//
#include "metrics.hpp"
#include <__filesystem/directory_iterator.h>
#include <fstream>

using namespace shrg;

void LoadProbabilities(const std::string& prob_path, GrammarMetrics::AgeMetrics& metrics) {
    std::ifstream file(prob_path);
    std::string line;
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string item;

        GrammarMetrics::RuleMetrics rule;
        std::getline(ss, item, ',');
        rule.id = std::stoi(item);

        while (std::getline(ss, item, ',')) {
            rule.probabilities.push_back(std::stod(item));
        }
        metrics.rules.push_back(rule);
    }
}

bool IsLexicalRule(const shrg::SHRG& shrg) {
    const auto& edges = shrg.fragment.edges;
    return std::all_of(edges.begin(), edges.end(),
                       [](const shrg::SHRG::Edge& e) { return e.is_terminal; });
}

double ComputeAvgDerivationDepth(const std::vector<GrammarMetrics::RuleMetrics>& rules,
                                 const std::vector<shrg::SHRG>& shrg_rules) {
    std::function<int(const SHRG&)> compute_depth = [&](const shrg::SHRG& rule) {
        if (rule.nonterminal_edges.empty()) return 1;

        int max_child_depth = 0;
        for (const auto* edge : rule.nonterminal_edges) {
            int child_depth = compute_depth(shrg_rules[edge->label]);
            max_child_depth = std::max(max_child_depth, child_depth);
        }
        return max_child_depth + 1;
    };

    int total_depth = 0;
    int count = 0;
    for (size_t i = 0; i < rules.size(); ++i) {
        total_depth += compute_depth(shrg_rules[i]);
        count++;
    }
    return count > 0 ? static_cast<double>(total_depth) / count : 0.0;
}

double ComputeKLDivergence(const std::vector<double>& p, const std::vector<double>& q) {
    double kl = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0 && q[i] > 0) {
            kl += p[i] * (std::log(p[i]) - std::log(q[i]));
        }
    }
    return kl;
}

void WriteAgeTransitionMetrics(int prev_age, int curr_age, const GrammarMetrics::ContinuityMetrics& metrics) {
    std::ofstream file("age_transitions.csv", std::ios::app);
    file << prev_age << ","
         << curr_age << ","
         << metrics.shared_rules << ","
         << metrics.avg_weight_change << ","
         << metrics.new_rules.size() << ","
         << metrics.disappeared_rules.size() << "\n";
}

void WriteCoreGrammarAnalysis(const std::vector<GrammarMetrics::CoreGrammarInfo>& core_rules, size_t num_ages) {
    std::ofstream file("core_grammar.csv");
    file << "rule_id,first_appearance,avg_weight,stability,presence_ratio\n";

    for (const auto& rule : core_rules) {
        double presence_ratio = std::count(rule.presence.begin(),
                                           rule.presence.end(), true) /
                                static_cast<double>(num_ages);

        file << rule.rule_id << ","
             << rule.first_appearance << ","
             << rule.avg_weight << ","
             << rule.weight_stability << ","
             << presence_ratio << "\n";
    }
}

void GrammarMetrics::ComputeMetrics(const std::string& base_path) {
    std::vector<AgeMetrics> all_metrics;

    // Get all age folders
    for (const auto& entry : std::filesystem::directory_iterator(base_path)) {
        if (!entry.is_directory()) continue;

        AgeMetrics age_metric;
        age_metric.month = std::stoi(entry.path().filename());

        // Load rules
        std::vector<shrg::SHRG> rules;
        shrg::TokenSet label_set;
        std::string rule_path = entry.path() / "for_induction/train.mapping.txt";
        shrg::SHRG::Load(rule_path, rules, label_set);

        // Load probabilities
        std::string prob_path = entry.path() / "induced_outputs/weight_history";
        LoadProbabilities(prob_path, age_metric);

        // Compute metrics
        StructuralAnalysis(age_metric);
        WeightDistributionAnalysis(age_metric);

        if (!all_metrics.empty()) {
            ContinuityAnalysis(all_metrics.back(), age_metric);
        }

        all_metrics.push_back(age_metric);
    }

    CoreGrammarAnalysis(all_metrics);
    WriteResults(all_metrics);
}

void GrammarMetrics::StructuralAnalysis(AgeMetrics& age) {
    // Compute rule complexity metrics
    for (auto& rule : age.rules) {
        rule.arity = rule.connected_nodes.size();
        rule.is_lexical = IsLexicalRule(rule);
    }

    age.lexical_rule_count = std::count_if(age.rules.begin(), age.rules.end(),
                                           [](const RuleMetrics& r) { return r.is_lexical; });
    age.structural_rule_count = age.rules.size() - age.lexical_rule_count;

    // Compute average derivation depth
    age.avg_derivation_depth = ComputeAvgDerivationDepth(age.rules);
}

void GrammarMetrics::WeightDistributionAnalysis(AgeMetrics& age) {
    const int num_iterations = age.rules[0].probabilities.size();
    age.rule_weight_kl.resize(num_iterations);

    // For each iteration
    for (int iter = 0; iter < num_iterations; iter++) {
        std::vector<double> learned_dist, count_dist;
        for (const auto& rule : age.rules) {
            learned_dist.push_back(rule.probabilities[iter]);
            count_dist.push_back(rule.baseline_prob);
        }

        // Compute KL divergence
        age.rule_weight_kl[iter] = ComputeKLDivergence(learned_dist, count_dist);
    }

    // Track major weight changes
    for (size_t i = 0; i < age.rules.size(); i++) {
        double weight_delta = age.rules[i].probabilities.back() - age.rules[i].probabilities.front();
        if (std::abs(weight_delta) > 0.1) { // Threshold for significant change
            age.weight_changes.push_back({i, weight_delta});
        }
    }
}

void GrammarMetrics::ContinuityAnalysis(const AgeMetrics& prev_age, const AgeMetrics& curr_age) {
    struct ContinuityMetrics {
        int shared_rules;
        double avg_weight_change;
        std::vector<int> new_rules;
        std::vector<int> disappeared_rules;
    } metrics;

    // Find shared rules and compute weight changes
    std::unordered_map<int, size_t> prev_rule_indices;
    for (size_t i = 0; i < prev_age.rules.size(); i++) {
        prev_rule_indices[prev_age.rules[i].id] = i;
    }

    for (size_t i = 0; i < curr_age.rules.size(); i++) {
        const auto& curr_rule = curr_age.rules[i];
        auto it = prev_rule_indices.find(curr_rule.id);

        if (it != prev_rule_indices.end()) {
            metrics.shared_rules++;
            const auto& prev_rule = prev_age.rules[it->second];
            double weight_change = curr_rule.probabilities.back() - prev_rule.probabilities.back();
            metrics.avg_weight_change += std::abs(weight_change);
        } else {
            metrics.new_rules.push_back(curr_rule.id);
        }
    }

    // Find disappeared rules
    for (const auto& prev_rule : prev_age.rules) {
        bool found = false;
        for (const auto& curr_rule : curr_age.rules) {
            if (prev_rule.id == curr_rule.id) {
                found = true;
                break;
            }
        }
        if (!found) {
            metrics.disappeared_rules.push_back(prev_rule.id);
        }
    }

    if (metrics.shared_rules > 0) {
        metrics.avg_weight_change /= metrics.shared_rules;
    }

    WriteAgeTransitionMetrics(prev_age.month, curr_age.month, metrics);
}

void GrammarMetrics::CoreGrammarAnalysis(const std::vector<AgeMetrics>& ages) {
    struct CoreGrammarInfo {
        int rule_id;
        int first_appearance;
        double avg_weight;
        double weight_stability;
        std::vector<bool> presence;
    };

    std::vector<CoreGrammarInfo> core_rules;

    // Initialize tracking for all rules
    std::unordered_map<int, size_t> rule_to_index;
    for (const auto& age : ages) {
        for (const auto& rule : age.rules) {
            if (rule_to_index.find(rule.id) == rule_to_index.end()) {
                rule_to_index[rule.id] = core_rules.size();
                core_rules.push_back({rule.id, -1, 0.0, 0.0,
                                      std::vector<bool>(ages.size(), false)});
            }
        }
    }

    // Analyze rule presence and weights across ages
    for (size_t age_idx = 0; age_idx < ages.size(); age_idx++) {
        const auto& age = ages[age_idx];
        for (const auto& rule : age.rules) {
            auto& core_rule = core_rules[rule_to_index[rule.id]];
            core_rule.presence[age_idx] = true;

            if (core_rule.first_appearance == -1) {
                core_rule.first_appearance = age.month;
            }

            double final_weight = rule.probabilities.back();
            core_rule.avg_weight += final_weight;
        }
    }

    // Compute statistics and identify core rules
    std::vector<CoreGrammarInfo> stable_core_rules;
    for (auto& rule : core_rules) {
        // Compute average weight and stability
        int presence_count = std::count(rule.presence.begin(), rule.presence.end(), true);
        if (presence_count > 0) {
            rule.avg_weight /= presence_count;

            // Compute weight stability
            double weight_var = 0.0;
            for (size_t age_idx = 0; age_idx < ages.size(); age_idx++) {
                if (rule.presence[age_idx]) {
                    const auto& age_rule = ages[age_idx].rules[rule_to_index[rule.id]];
                    double weight_diff = age_rule.probabilities.back() - rule.avg_weight;
                    weight_var += weight_diff * weight_diff;
                }
            }
            rule.weight_stability = sqrt(weight_var / presence_count);

            // Identify stable core rules
            if (presence_count >= ages.size() * 0.7 && // Present in 70% of ages
                rule.weight_stability < 0.2) {         // Weight relatively stable
                stable_core_rules.push_back(rule);
            }
        }
    }

    WriteCoreGrammarAnalysis(stable_core_rules, ages.size());
}

// Helper function to write results in a format suitable for Python plotting
void GrammarMetrics::WriteResults(const std::vector<AgeMetrics>& metrics) {
    // Write structural metrics
    std::ofstream struct_out("structural_metrics.csv");
    struct_out << "age,lexical_rules,structural_rules,avg_depth\n";
    for (const auto& age : metrics) {
        struct_out << age.month << ","
                   << age.lexical_rule_count << ","
                   << age.structural_rule_count << ","
                   << age.avg_derivation_depth << "\n";
    }

    // Write weight distribution metrics
    std::ofstream weight_out("weight_metrics.csv");
    weight_out << "age,iteration,kl_divergence\n";
    for (const auto& age : metrics) {
        for (size_t iter = 0; iter < age.rule_weight_kl.size(); iter++) {
            weight_out << age.month << ","
                       << iter << ","
                       << age.rule_weight_kl[iter] << "\n";
        }
    }

    // Write individual rule trajectories
    std::ofstream rule_out("rule_trajectories.csv");
    rule_out << "age,rule_id,is_lexical,arity,final_weight\n";
    for (const auto& age : metrics) {
        for (const auto& rule : age.rules) {
            rule_out << age.month << ","
                     << rule.id << ","
                     << rule.is_lexical << ","
                     << rule.arity << ","
                     << rule.probabilities.back() << "\n";
        }
    }
}