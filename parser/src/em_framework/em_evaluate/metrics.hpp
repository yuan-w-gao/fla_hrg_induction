//
// Created by Yuan Gao on 06/12/2024.
//

#ifndef SHRG_GRAPH_PARSER_METRICS_HPP
#define SHRG_GRAPH_PARSER_METRICS_HPP
#include <vector>

#include "../em_base.hpp"

struct GrammarMetrics {
    struct RuleMetrics {
        int id;
        bool is_lexical;
        int arity;
        std::vector<double> probabilities;
        double baseline_prob;
        std::vector<int> connected_nodes;
    };

    struct AgeMetrics {
        int month;
        std::vector<RuleMetrics> rules;
        double avg_derivation_depth;
        int lexical_rule_count;
        int structural_rule_count;
        std::vector<double> rule_weight_kl;
        std::vector<std::pair<int, double>> weight_changes;
    };

    struct ContinuityMetrics {
        int shared_rules;
        double avg_weight_change;
        std::vector<int> new_rules;
        std::vector<int> disappeared_rules;
        ContinuityMetrics() : shared_rules(0), avg_weight_change(0.0) {}
    };

    struct CoreGrammarInfo {
        int rule_id;
        int first_appearance;
        double avg_weight;
        double weight_stability;
        std::vector<bool> presence;
    };

    static void ComputeMetrics(const std::string& base_path);
    static void StructuralAnalysis(AgeMetrics& age);
    static void WeightDistributionAnalysis(AgeMetrics& age);
    static void ContinuityAnalysis(const AgeMetrics& age1, const AgeMetrics& age2);
    static void CoreGrammarAnalysis(const std::vector<AgeMetrics>& ages);
    static void WriteResults(const std::vector<AgeMetrics>& metrics);

  private:

};
#endif // SHRG_GRAPH_PARSER_METRICS_HPP
