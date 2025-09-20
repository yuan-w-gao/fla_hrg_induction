# -*- coding: utf-8 -*-

from overrides import overrides

from pyshrg_utils import iter_items

from .single_thread import SingleThread, to_device_recursively

BATCH_SIZE = 1000


class FullSearch(SingleThread):
    @overrides
    def decode_one(self, node_embeddings, context, graph, batcher, parse_only):
        model = self.model
        device = node_embeddings.device

        all_chart_items = list(iter_items(context, context.result_item))
        num_chart_items = len(all_chart_items)

        for start in range(0, num_chart_items, BATCH_SIZE):
            batch_chart_items = all_chart_items[start:min(start + BATCH_SIZE, num_chart_items)]
            inputs = to_device_recursively(
                batcher.hrgs([batcher.collect_derivation(context, graph, batch_chart_items)]),
                device
            )

            partitions, hrgs = model.compute_partitions(inputs, node_embeddings)
            hrg_logits = model.compute_hrg_logits(inputs, partitions, hrgs, min_hrg_choices=1)[0]

            for score, chart_item in zip(hrg_logits, batch_chart_items):
                chart_item.score = score

        root_item = context.result_item
        context.set_best_item(root_item)

        all_chart_items = context.find_best_derivation(root_item)

        if all_chart_items and not parse_only:
            inputs = to_device_recursively(
                batcher.hrgs([batcher.collect_derivation(context, graph, all_chart_items)]),
                device
            )

            # shape: [batch_size, num_cfg_choices, partition_size]
            partitions, hrgs = model.compute_partitions(inputs, node_embeddings)

            inputs = to_device_recursively(
                batcher.cfgs(
                    [{'shrg': [[cfg.shrg_index for cfg in chart_item.grammar.iter_cfgs()]
                               for chart_item in all_chart_items]}]
                ),
                device
            )

            cfg_logits = model.compute_cfg_logits(inputs, partitions)

            for chart_item, index in zip(all_chart_items, cfg_logits.argmax(-1)):
                chart_item.cfg_index = index.item()

        return self.collect_result(context, graph, parse_only=parse_only)
