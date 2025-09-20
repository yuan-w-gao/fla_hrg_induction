# -*- coding: utf-8 -*-

from overrides import overrides

from framework.torch_extra.utils import to_device_recursively

from .base_strategy import BaseStrategy


def select_best_partitions(item_head, all_items, scores):
    best_partition_index = 0

    if len(all_items) > 1:
        best_partition_index = scores.argmax().item()
        tmp = all_items[best_partition_index]
        if item_head is not tmp:  # now we have found the correct partition
            item_head.swap(tmp)

    return best_partition_index


class SingleThread(BaseStrategy):
    def decode_one(self, node_embeddings, context, graph, batcher, parse_only):
        model = self.model
        device = node_embeddings.device

        stack = [context.result_item]
        while stack:
            item_head = stack.pop()
            chart_items = list(item_head.all())

            inputs = to_device_recursively(
                batcher.hrgs([batcher.collect_derivation(context, graph, chart_items)]),
                device
            )

            partitions, hrgs = model.compute_partitions(inputs, node_embeddings)
            hrg_logits = model.compute_hrg_logits(inputs, partitions, hrgs, min_hrg_choices=1)[0]

            best_partition_index = select_best_partitions(item_head, chart_items, hrg_logits)

            shrg_rule = item_head.grammar
            num_choices = shrg_rule.size
            if num_choices > 1 and not parse_only:
                # shape: [1, partition_size]
                partition = partitions[best_partition_index].unsqueeze(0)
                # shape: [1, num_choices]
                inputs = to_device_recursively(
                    batcher.cfgs([{'shrg': [[cfg.shrg_index for cfg in shrg_rule.iter_cfgs()]]}]),
                    device
                )

                cfg_logits = model.compute_cfg_logits(inputs, partition)

                # index of the cfg rule in this shrg rule
                item_head.cfg_index = cfg_logits[0].argmax().item()

            left_ptr, right_ptr = context.split_item(item_head)
            if right_ptr:
                stack.append(right_ptr)
            if left_ptr:
                stack.append(left_ptr)

        context.set_best_item(context.result_item)

        return self.collect_result(context, graph, parse_only=parse_only)

    @overrides
    def decode(self, batch_features, inputs, parse_only=True):
        context = self.manager.get_context(0)

        node_embeddings = self.model.run_encoder(inputs)

        results = []
        for index, features in enumerate(batch_features):
            graph = features.original_object['graph']

            result = None
            if self.parse(context, graph):
                result = self.decode_one(
                    node_embeddings[index:index + 1], context, graph,
                    inputs.batcher,
                    parse_only=parse_only
                )

            results.append(result)

        return results
