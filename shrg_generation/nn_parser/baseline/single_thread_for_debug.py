# -*- coding: utf-8 -*-

import torch.nn.functional as F
from overrides import overrides

from framework.torch_extra.utils import to_device_recursively

from .multi_threads import MultiThreads
from .single_thread import select_best_partitions


def collect_hrg_parts(current_step, context, graph, item_head, chart_items, hrg_logits):
    step = current_step[0]

    step['edges'] = chart_items[0].edge_set.to_edge_indices()

    partitions = step['partitions'] = []

    scores = F.softmax(hrg_logits, dim=-1)
    for index, chart_item in enumerate(chart_items):
        assert chart_item.edge_set.to_edge_indices() == step['edges']
        assert chart_item.node_mapping == chart_items[0].node_mapping

        left, right = context.split_item(chart_item)
        partitions.append({
            'index': chart_item.grammar_index,
            'score': scores[index].item(),
            'mapping': context.full_mapping_of_item(chart_item, graph),
            'left': (left.edge_set.to_edge_indices() if left is not None else None),
            'right': (right.edge_set.to_edge_indices() if right is not None else None)
        })

    best_partition_index = select_best_partitions(item_head, chart_items, hrg_logits)

    step['index'] = best_partition_index

    return best_partition_index


class MultiThreadsForDebug(MultiThreads):
    @overrides
    def decode_one(self, node_embeddings, context, graph, batcher, parse_only):
        model = self.model
        device = node_embeddings.device

        root_step = [{}, None, None]
        stack = [(context.result_item, root_step)]
        while stack:
            item_head, current_step = stack.pop()
            chart_items = list(item_head.all())

            inputs = to_device_recursively(
                batcher.hrgs([batcher.collect_derivation(context, graph, chart_items)]),
                device
            )

            partitions, hrgs = model.compute_partitions(inputs, node_embeddings)
            hrg_logits = model.compute_hrg_logits(inputs, partitions, hrgs, min_hrg_choices=1)[0]

            best_partition_index = collect_hrg_parts(
                current_step, context, graph, item_head, chart_items, hrg_logits
            )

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

                current_step[0]['cfg_index'] = item_head.cfg_index
                current_step[0]['cfg_scores'] = F.softmax(cfg_logits[0], dim=-1).cpu().tolist()
            else:
                current_step[0]['cfg_index'] = 0
                current_step[0]['cfg_scores'] = [1] + [0] * (num_choices - 1)

            left_ptr, right_ptr = context.split_item(item_head)
            if right_ptr:
                right_step = current_step[2] = [{}, None, None]
                stack.append((right_ptr, right_step))
            if left_ptr:
                left_step = current_step[1] = [{}, None, None]
                stack.append((left_ptr, left_step))

        context.set_best_item(context.result_item)

        return root_step, self.collect_result(context, graph, parse_only=parse_only)
