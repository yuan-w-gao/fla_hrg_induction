# -*- coding: utf-8 -*-

import pyshrg

PROPERTY_NAMES = ['tense', 'num', 'pers', 'prog', 'perf']


def graph_to_dict(graph: pyshrg.EdsGraph):
    node_labels = []
    node_lemmas = []
    node_properties = []
    nodes = graph.nodes

    for node in nodes:  # type: pyshrg.EdsGraph.Node
        if node.label.startswith('_'):
            label = node.label[1:].split('_', 1)[1]
            lemma = node.lemma.lower()
        else:
            label = node.label
            lemma = node.lemma.lower() if node.carg == '#' else node.carg.lower()

        node_labels.append(label)
        node_lemmas.append(lemma)
        node_properties.append(node.properties)

    incoming_indices = [[i] for i in range(len(nodes))]
    outgoing_indices = [[i] for i in range(len(nodes))]
    incoming_labels = [['Self'] for _ in range(len(nodes))]
    outgoing_labels = [['Self'] for _ in range(len(nodes))]

    for edge in graph.edges:  # type: pyshrg.EdsGraph.Edge
        linked_nodes = edge.linked_nodes
        if len(linked_nodes) < 2:
            continue

        from_node, to_node = linked_nodes

        incoming_indices[to_node.index].append(from_node.index)
        incoming_labels[to_node.index].append(edge.label)
        outgoing_indices[from_node.index].append(to_node.index)
        outgoing_labels[from_node.index].append(edge.label)

    return {
        'sentence': graph.lemma_sequence,
        'node_ids': [node.id for node in nodes],
        'lemmas': node_lemmas,
        'properties': [
            ('label', node_labels), *zip(PROPERTY_NAMES, zip(*node_properties))
        ],
        'incoming_indices': incoming_indices,
        'outgoing_indices': outgoing_indices,
        'incoming_labels': incoming_labels,
        'outgoing_labels': outgoing_labels,
        'sample_id': graph.sentence_id
    }
