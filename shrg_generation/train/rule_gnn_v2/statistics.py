# -*- coding: utf-8 -*-

from overrides import overrides

from ..rule_gnn_v1 import SHRGStatistics as SHRGStatisticsBase


class SHRGStatistics(SHRGStatisticsBase):
    @overrides
    def batchify_hrgs(self, rule_indices, training):
        return self._batchify_hrgs([self.hrg_features[_] for _ in rule_indices], training)
