# -*- coding: utf-8 -*-

EMPTY_FRAGMENT = ([], [], [], [])


def collect_shrgs(rule, gold_shrg_index):
    assert any((cfg_rule.shrg_index == gold_shrg_index) for cfg_rule in rule.iter_cfgs())

    shrgs = ([gold_shrg_index] +
             [cfg_rule.shrg_index
              for cfg_rule in rule.iter_cfgs()
              if cfg_rule.shrg_index != gold_shrg_index])

    return shrgs


def export_derivation(manager, derivation):
    steps = []
    hrgs = []
    shrgs = []
    center_parts = []
    left_parts = []
    right_parts = []
    partition_mappings = []

    for step, partitions in enumerate(derivation):
        if partitions is None:
            continue
        shrg_index, partitions = partitions

        rule = manager.get_shrg(shrg_index)
        assert manager.get_hrg(partitions[0][0]) is rule

        shrgs.append(collect_shrgs(rule, shrg_index))

        steps.append((step, len(partitions)))

        for hrg_index, center, left, right, mapping in partitions:
            hrgs.append(hrg_index)
            partition_mappings.append(mapping)
            center_parts.append(center)
            left_parts.append(left or EMPTY_FRAGMENT)
            right_parts.append(right or EMPTY_FRAGMENT)

    # hrgs: [num_partitions]
    return {
        'steps': steps,  # [num_steps]
        'shrg': shrgs,  # [num_steps, num_choices] index of the shrg rule of each step
        'hrg': hrgs,  # [num_partitions] index of the hrg rule of each partition
        'center': center_parts,  # [num_partitions]
        'left': left_parts,  # [num_partitions, 4]
        'right': right_parts,  # [num_partitions, 4]
        'node_mappings': partition_mappings
    }
