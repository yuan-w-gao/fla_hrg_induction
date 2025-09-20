# -*- coding: utf-8 -*-

from graphviz import Digraph


def draw_eds_graph(original_eds, modified_eds, mapping):
    dot = Digraph(graph_attr={'label': modified_eds.sentence})

    merged_nodeids = set(mapping.values())

    for node in original_eds.nodes():
        label = str(node.pred)
        if node.lnk.data:
            label += '<{}:{}>'.format(*node.lnk.data)

        nodeid = node.nodeid
        attrs = {}
        if nodeid in mapping:
            attrs['color'] = 'grey'
        elif nodeid in merged_nodeids:
            attrs['color'] = 'red'
        if nodeid == original_eds.top:
            attrs['shape'] = 'rectangle'
        dot.node(nodeid, label=label, _attributes=attrs)

        mappedid = mapping.get(nodeid, nodeid)
        modified_edges = set([(mappedid, label, targetid)
                              for label, targetid in modified_eds.edges(mappedid).items()])
        original_edges = set([(nodeid, label, targetid)
                              for label, targetid in original_eds.edges(nodeid).items()])
        for edge in modified_edges | original_edges:
            attrs = {}
            if edge in original_edges and edge not in modified_edges:
                attrs['color'] = 'grey'
            elif edge not in original_edges and edge in modified_edges:
                attrs['color'] = 'red'
            dot.edge(edge[0], edge[2], label=edge[1], _attributes=attrs)

    return dot
