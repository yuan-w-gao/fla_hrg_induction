# -*- coding: utf-8 -*-

import torch
from overrides import overrides

from framework.common.utils import DotDict
from framework.data.graph import batchify, convert_sample_to_features
from framework.data.vocab import Tokens
from framework.torch_extra.utils import pad_and_stack_1d

from ..baseline.statistics import init_cfgs
from ..statistics import SHRGStatistics as SHRGStatisticsBase

BOOL = getattr(torch, 'bool', 'uint8')

PADDING = 0
INTERNAL = 1
EDGE = 2
ROOT = 3


def shrg_to_dict(rule):
    node_types = [INTERNAL] * len(rule.nodes)

    for external_id, node in enumerate(rule.external_nodes, ROOT + 1):
        node_types[node.index] = external_id

    node_types = [ROOT] + node_types
    node_labels = ['#'] * len(node_types)
    node_lemmas = ['#'] * len(node_types)

    node_labels[0] = rule.label

    edges = []
    for i in range(1, len(node_types)):
        edges.append((0, i, 'Root'))

    nonterminals = [0]
    lexicons = []
    for edge in rule.terminal_edges:
        label = edge.label
        linked_nodes = edge.linked_nodes
        assert edge.is_terminal
        from_node = linked_nodes[0].index + 1
        if len(linked_nodes) == 1:
            if label.startswith('_'):
                lemma, label = label[1:].split('_', 1)
                lemma = lemma.split('/', 1)[0]
                if label == 'X':
                    label = Tokens.UNK
                node_lemmas[from_node] = lemma
                node_labels[from_node] = label
                lexicons.append(from_node)
            else:
                node_labels[from_node] = label
        else:
            assert len(linked_nodes) == 2
            to_node = linked_nodes[1].index + 1
            edges.append((from_node, to_node, label))

    for edge in rule.nonterminal_edges:
        linked_nodes = edge.linked_nodes
        from_node = len(node_types)
        nonterminals.append(from_node)
        node_types.append(EDGE)
        node_labels.append(edge.label)
        node_lemmas.append('#')
        for index, node in enumerate(linked_nodes):
            edges.append((from_node, node.index + 1, f'{index}'))

    incoming_indices = [[i] for i in range(len(node_types))]
    outgoing_indices = [[i] for i in range(len(node_types))]
    incoming_labels = [['Self'] for _ in range(len(node_types))]
    outgoing_labels = [['Self'] for _ in range(len(node_types))]

    for from_node, to_node, label in edges:
        incoming_indices[to_node].append(from_node)
        incoming_labels[to_node].append(label)
        outgoing_indices[from_node].append(to_node)
        outgoing_labels[from_node].append(label)

    return {
        'lexicons': lexicons,
        'lemmas': node_lemmas,
        'types': node_types,
        'labels': node_labels,
        'nonterminals': nonterminals,
        'incoming_indices': incoming_indices,
        'outgoing_indices': outgoing_indices,
        'incoming_labels': incoming_labels,
        'outgoing_labels': outgoing_labels
    }


class SHRGStatistics(SHRGStatisticsBase):
    class Options(SHRGStatisticsBase.Options):
        nonterminal_mask_rate: float = 0

    def do_restore_features(self, features, feed_dict):
        feed_dict['lemmas'] = self.get('lemma').ids_to_words(features.words)
        feed_dict['types'] = features.types
        features['labels'] = self.get('label').ids_to_words(features.labels)

        feed_dict.update(
            incoming_labels=[self.get('edge').ids_to_words(_) for _ in features.incoming_labels],
            outgoing_labels=[self.get('edge').ids_to_words(_) for _ in features.outgoing_labels]
        )

    def convert_rule_to_features(self, rule):
        features = convert_sample_to_features(
            rule,
            node_vocab=self.get('lemma'),
            edge_vocab=self.get('edge'),
            nodes_key='lemmas'
        )
        features.types = torch.tensor(rule['types'])
        features.labels = torch.tensor(self.get('label').words_to_ids(rule['labels']))
        features.nonterminals = torch.tensor(rule['nonterminals'])

        if self.nonterminal_mask_rate > 0:
            lexicons = torch.zeros(len(rule['labels']), dtype=BOOL)
            for index in rule['lexicons']:
                lexicons[index] = True
            features.lexicons = lexicons

        return features

    def batchify_cfgs(self, list_of_rule_indices, training):
        mappings = {}
        rules = []
        new_list_of_indices = []
        for rule_indices in list_of_rule_indices:
            new_indices = []

            for rule_index in rule_indices:
                rule_index = self.cfg_mappings[rule_index]
                new_index = mappings.get(rule_index)
                if new_index is None:
                    new_index = mappings[rule_index] = len(mappings)
                    rules.append(self.cfg_features[rule_index])

                new_indices.append(new_index)

            new_list_of_indices.append(torch.tensor(new_indices))

        return DotDict(
            tokens=pad_and_stack_1d(rules),
            lengths=torch.tensor([len(_) for _ in rules]),
            mappings=pad_and_stack_1d(new_list_of_indices, pad=-1),
        )

    def _batchify_hrgs(self, rules, training):
        label_vocab = self.get('label')

        inputs = batchify(rules, node_vocab=self.get('lemma'), edge_vocab=self.get('edge'))

        inputs.lemmas = inputs.pop('words')
        inputs.nonterminals = pad_and_stack_1d([rule.nonterminals for rule in rules])
        inputs.nonterminals_mask = pad_and_stack_1d(
            [torch.ones(len(rule.nonterminals), dtype=BOOL) for rule in rules],
            dim=3
        )
        inputs.types = pad_and_stack_1d([rule.types for rule in rules])
        inputs.labels = pad_and_stack_1d([rule.labels for rule in rules], pad=label_vocab.pad_id)

        if training and self.nonterminal_mask_rate > 0:
            mask = torch.empty(inputs.labels.size()) \
                        .uniform_(0, 1) \
                        .le(self.nonterminal_mask_rate) \
                        .logical_and_(pad_and_stack_1d([rule.lexicons for rule in rules]))
            inputs.labels[mask] = label_vocab.unk_id

        return inputs

    def batchify_hrgs(self, rule_indices, training):
        mappings = {}
        rules = []
        new_indices = []
        for rule_index in rule_indices:
            new_index = mappings.get(rule_index)
            if new_index is None:
                new_index = mappings[rule_index] = len(mappings)
                rules.append(self.hrg_features[rule_index])

            new_indices.append(new_index)

        inputs = self._batchify_hrgs(rules, training)

        inputs.mappings = torch.tensor(new_indices)

        return inputs

    @overrides
    def _load(self, rules_path):
        super()._load(rules_path)

        edge_vocab = self.new('edge')
        lemma_vocab = self.new('lemma')
        label_vocab = self.new('label')

        self.cfgs, self.cfg_mappings = init_cfgs(self._manager)

        self.hrg_features = hrgs = []
        self.cfg_features = cfgs = [None] * len(self.cfgs)

        for cfg, index in self.cfgs.items():
            label_vocab.update(cfg)
            cfgs[index] = torch.tensor(label_vocab.words_to_ids(cfg))

        for rule in self._manager.iter_hrgs():
            if rule.is_empty:
                hrgs.append(None)
                continue

            rule = shrg_to_dict(rule)

            lemma_vocab.update(rule['lemmas'])
            label_vocab.update(rule['labels'])
            edge_vocab.update(label for labels in rule['incoming_labels'] for label in labels)
            edge_vocab.update(label for labels in rule['outgoing_labels'] for label in labels)

            hrgs.append(self.convert_rule_to_features(rule))
