# -*- coding: utf-8 -*-

from overrides import overrides

import pyshrg

from .single_thread import SingleThread


class MultiThreads(SingleThread):
    def __init__(self, model, statistics):
        super().__init__(model, statistics)

        self.runner = pyshrg.Runner(self.manager)

    @overrides
    def parse(self, batch):
        results = self.runner(batch[1])

        indices, contexts, graphs = [], [], []

        for context_index, (index, graph, code) in enumerate(zip(*batch, results)):
            if code != pyshrg.ParserError.kNone:
                self._skipped[graph.sentence_id] = code
            else:
                indices.append(index)
                contexts.append(self.manager.get_context(context_index))
                graphs.append(graph)

        return indices, contexts, graphs

    def _get_batches(self, input_graphs, batch_size):
        batches = []
        batch_graphs = []
        batch_indices = []
        for index, graph in enumerate(input_graphs):
            if graph.sentence_id in self._skipped:
                continue

            batch_indices.append(index)
            batch_graphs.append(graph)
            if len(batch_graphs) == batch_size:
                batches.append((batch_indices, batch_graphs))
                batch_indices = []
                batch_graphs = []

        if batch_graphs:
            batches.append((batch_indices, batch_graphs))

        return batches

    @overrides
    def decode(self, batch_features, inputs, parse_only=True):
        node_embeddings = self.model.run_encoder(inputs)

        context_size = self.manager.context_size

        batches = self._get_batches(
            [features.original_object['graph'] for features in batch_features],
            context_size
        )

        results = [None] * len(batch_features)
        for batch in batches:
            for index, context, graph in zip(*self.parse(batch)):
                results[index] = self.decode_one(
                    node_embeddings[index:index + 1], context, graph,
                    inputs.batcher,
                    parse_only=parse_only
                )

        return results
