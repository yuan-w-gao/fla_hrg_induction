# -*- coding: utf-8 -*-

import pyshrg


def extract_tree(context, graph):
    manager = context.manager
    all_edges = graph.edges

    derivation = []
    for node in context.derivation:
        edges = []
        for edge_index in node.item.edge_set.to_edge_indices():
            edge = all_edges[edge_index]
            edges.append((*(node.id for node in edge.linked_nodes), edge.label))

        children = list(node.children)
        assert len(children) <= 2
        children += [-1] * (2 - len(children))
        derivation.append([
            (node.grammar.label, tuple(sorted(edges))),
            manager.index_of_hrg(node.grammar),
            None,
            *children
        ])
    return derivation


class BaseStrategy(object):
    def __init__(self, model, statistics):
        self.manager = pyshrg.get_manager()

        self.model = model
        self.statistics = statistics
        self._skipped = {}

    def state_dict(self):
        return {'skipped': self._skipped}

    def load_state_dict(self, saved_state):
        self._skipped = saved_state['skipped']

    def parse(self, context, graph):
        sentence_id = graph.sentence_id
        if sentence_id in self._skipped:
            return False

        code = context.parse(graph)
        if code == pyshrg.ParserError.kNone:
            return True

        self._skipped[graph.sentence_id] = code
        return False

    def collect_result(self, context, graph, parse_only=True):
        # make sure derivation is prepared
        context.generate(attach_properties=False)

        if parse_only:
            return extract_tree(context, graph)
        else:
            return context.sentence.lower().strip()

    def decode(self, inputs, parse_only=True):
        raise NotImplementedError()
