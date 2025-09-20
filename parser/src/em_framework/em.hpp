//
// Created by Yuan Gao on 04/06/2024.
//
#pragma once

#include <optional>
#include "../manager.hpp"
#include "em_base.hpp"
#include "em_types.hpp"
#include "em_utils.hpp"

namespace shrg {
namespace em {

class EM : public EMBase {
  public:
    EM(RuleVector &shrg_rules, std::vector<EdsGraph> &graphs, Context *context, double threshold);
    EM(RuleVector &shrg_rules, std::vector<EdsGraph> &graphs, Context *context, double threshold, std::string dir);
    EM(RuleVector &shrg_rules, std::vector<EdsGraph> &graphs, Context *context, double threshold, std::string dir, int timeout_seconds);
    double computeInside(ChartItem *root);

    void run() override;
    void run_from_saved();

  protected:
    double prev_ll;
    double max_change;
    int max_change_ind;

    bool converged() const override;
    void computeExpectedCount(ChartItem *root, double pw) override;
    void updateEM() override;

    void computeOutsideNode(ChartItem *root, NodeLevelPQ &pq);
    void computeOutside(ChartItem *root);
    float FindBestDerivationWeight(Generator *generator, ChartItem *root_ptr);
    void writeTreeScoresToDir(const std::string& filename,
                                  const std::vector<double>& scores);

    LabelToRule rule_dict;

  private:
    LabelToRule getRuleDict();
};

} // namespace em
} // namespace shrg

