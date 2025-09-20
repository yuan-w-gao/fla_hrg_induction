# -*- coding: utf-8 -*-

import glob
import gzip
import os
import pickle
import re

import SHRG.utils.span as S
from framework.common.logger import LOGGER, open_file
from framework.cython_utils import longest_common_subsequence
from SHRG.graph_io import eds_reader_interal
from SHRG.shrg_compound_split import IS_NOT_LEXICAL_EDGE
from SHRG.utils.lexicon import get_wordnet

from .reader import EMPTY, load_ontonotes

ENTITY_LABELS = {'pron', 'named', 'named_n', 'recip_pro',
                 'mofy', 'dofw', 'person', 'yofc',
                 'numbered_hour', 'thing', 'generic_entity'}
SPEICAL_LABELS = {'nominalization', 'implicit_conj', 'subord', 'appos'} | IS_NOT_LEXICAL_EDGE


def trim_span(span, tokens):
    start, end = span
    while tokens[end] == EMPTY or tokens[end] in '.,':
        end -= 1
    while tokens[start] == EMPTY:
        start += 1
    return start, end


def filter_node_by_label_and_postag(label, postag):
    if label.startswith('_'):
        return postag in 'nuc'
    return not label.endswith('_q') and \
        not label.endswith('_q_dem') and \
        not label.endswith('_d') and \
        label not in SPEICAL_LABELS


def is_entity_node(node):
    if not isinstance(node, str):
        node = str(node.pred)
    return node in ENTITY_LABELS or node.startswith('_')


def is_node_match_lexicon(node, lexicon, wordnet):
    string = lexicon.string
    if node.carg == string:
        return True
    node_lemma = node.pred.lemma
    if node_lemma == 'percent' and string == '%':
        return True
    if node_lemma is not None:
        node_lemma = node_lemma.lower()
        for pos in ('n', 'v', 'a'):
            lemma = wordnet.lemmatize(string.lower(), pos)
            if lemma == node_lemma:
                return True
    return False


def nodes_to_labels(nodes):
    return [str(node.pred) for node in nodes]


def lowest_common_ancestor(node1, node2):
    path1 = []
    path2 = []
    while node1 is not None:
        path1.append(node1)
        node1 = node1.parent
    while node2 is not None:
        path2.append(node2)
        node2 = node2.parent

    node = None
    while path1[-1] is path2[-1]:
        node = path1.pop()
        path2.pop()

    return node


def select_best_node(covered_nodes, head_lexicon, eds_graph):
    num_nodes = len(covered_nodes)
    if num_nodes == 0:
        LOGGER.warning('empty %s', head_lexicon)
        return None

    entity_nodes = list(filter(is_entity_node, covered_nodes))
    if len(entity_nodes) == 1:
        LOGGER.debug('>>> use %s: %s',
                     nodes_to_labels(entity_nodes), nodes_to_labels(covered_nodes))
        return entity_nodes[0]

    if len(entity_nodes) >= 2:
        node = None
        wordnet = get_wordnet()
        for n in entity_nodes:
            if is_node_match_lexicon(n, head_lexicon, wordnet):
                node = n
                break

        if node is not None:
            LOGGER.debug('>>> use %s: %s', str(node.pred), nodes_to_labels(entity_nodes))
            return node

    poss_or_part_of_nodes = list(filter(lambda x: str(x.pred) in {'poss', 'part_of'},
                                        covered_nodes))
    if poss_or_part_of_nodes:
        assert len(poss_or_part_of_nodes) == 1
        node = poss_or_part_of_nodes[0]
        label = str(node.pred)
        if label == 'poss':
            LOGGER.debug('>>> use ARG2 of poss')
            return eds_graph.node(eds_graph.edges(node.nodeid)['ARG2'])
        elif label == 'part_of':
            LOGGER.debug('>>> use ARG1 of part_of')
            return eds_graph.node(eds_graph.edges(node.nodeid)['ARG1'])

    real_entity_nodes = []
    for node in entity_nodes:
        start, end = node.lnk.data
        if end - start > 2 * len(head_lexicon.string):  # remove node with too large span
            continue
        real_entity_nodes.append(node)

    if len(real_entity_nodes) == 1:
        LOGGER.debug('>>> use %s: %s',
                     nodes_to_labels(real_entity_nodes), nodes_to_labels(entity_nodes))
        return real_entity_nodes[0]

    if len(entity_nodes) == 2:
        n1, n2 = entity_nodes
        other_nodes = [node for node in covered_nodes if node not in entity_nodes]
        if all(str(node.pred) == 'compound' for node in other_nodes):
            compound_nodes = other_nodes
            compound_ARG1s = [eds_graph.node(eds_graph.edges(node.nodeid)['ARG1'])
                              for node in compound_nodes]
            if len(set(id(x) for x in compound_ARG1s)) == 1:  # all compounds have a common ARG1
                return compound_ARG1s[0]

    LOGGER.warning('??? %s %s %s %s',
                   eds_graph.sentence_id,
                   nodes_to_labels(covered_nodes), head_lexicon, real_entity_nodes)

    return None


def collect_nodes_by_span(eds_span, nodes, reverse=False):
    covered_nodes = []
    for node in nodes:
        node_span = node.lnk.data
        if (reverse and S.contains(eds_span, node_span)) or \
           (not reverse and S.contains(node_span, eds_span)):
            if filter_node_by_label_and_postag(str(node.pred), node.pred.pos):
                covered_nodes.append(node)
    return covered_nodes


def find_topmost_node(nodes, eds_graph):
    if len(nodes) == 1:
        return nodes[0].nodeid

    def _reachable_nodes(rootid):
        visited = set([rootid])
        stack = [rootid]
        while stack:
            nodeid = stack.pop()
            for targetid in eds_graph.edges(nodeid).items():
                if targetid not in visited:
                    visited.add(targetid)
                    stack.append(targetid)
        return len(visited)

    nodes = sorted(((_reachable_nodes(node.nodeid), node.nodeid) for node in nodes), reverse=True)
    return nodes[0][1]


def align_ontonote_with_eds(ontonote_data, eds_graph, single_sentence=True):
    leaves = ontonote_data['leaves']
    corefs = ontonote_data['corefs']
    tree = ontonote_data['tree']

    ontonote_sentence = ''.join(leaves)
    eds_sentence = eds_graph.sentence

    assert len(leaves) == len(tree)
    offset = 0
    for leaf, lexicon in zip(leaves, tree):
        lexicon.span = offset, offset + len(leaf) - 1
        offset += len(leaf)

    pairs = dict(longest_common_subsequence(ontonote_sentence, eds_sentence, return_path=True))
    nodes = eds_graph.nodes()

    coreference_nodeids = [] if single_sentence else {}
    for ref_id, refs in corefs.items():
        if single_sentence and len(refs) < 2:
            continue

        selected_eds_nodes = set()
        for label, span in refs:
            start, end = trim_span(span, leaves)
            ancestor = None
            if start != end:
                ancestor = lowest_common_ancestor(tree[start], tree[end])
                head_lexicon = ancestor.index
            else:
                head_lexicon = tree[start]

            if ancestor is not None and any(child.tag == 'CC' for child in ancestor.children):
                try:
                    total_span = pairs[tree[start].span[0]], pairs[tree[end].span[1]]
                    covered_nodes = collect_nodes_by_span(total_span, nodes, True)
                    conj_nodes = list(filter(lambda x: str(x.pred) in {'_and_c', '_or_c'},
                                             covered_nodes))
                    if conj_nodes:
                        LOGGER.info('>>> conjunction %s %s %s',
                                    eds_graph.sentence_id, ancestor, leaves[start: end + 1])
                        selected_eds_nodes.add(find_topmost_node(conj_nodes, eds_graph))
                        continue
                except KeyError:
                    pass

            eds_span = pairs[head_lexicon.span[0]], pairs[head_lexicon.span[1]]
            covered_nodes = collect_nodes_by_span(eds_span, nodes)

            node = select_best_node(covered_nodes, head_lexicon, eds_graph)
            if node is not None:
                selected_eds_nodes.add(node.nodeid)

        if single_sentence and len(selected_eds_nodes) < 2:
            if S.is_nested_spans(set(span for _, span in refs)):
                LOGGER.debug('>>> nested spans')
            else:
                LOGGER.warning('!!! %s %s %s', eds_graph.sentence_id, refs, selected_eds_nodes)
            continue

        if single_sentence:
            coreference_nodeids.append(selected_eds_nodes)
        else:
            coreference_nodeids[ref_id] = selected_eds_nodes

    return coreference_nodeids


def check_coreferences(coreferences):
    for i, refs1 in enumerate(coreferences):
        for refs2 in coreferences[i + 1:]:
            if refs2.intersection(refs1):
                return False
    return True


def find_node_in_spans(node, spans):
    nstart = node.lnk.data[0]
    for i, (start, _) in enumerate(spans):
        if nstart <= start:
            break
    return i


def merge_pronouns_inplace(eds_graph, mapping):
    nodes = eds_graph.nodes()
    edges = {}
    for node in nodes:
        sourceid = node.nodeid
        if str(node.pred).endswith('_q') and eds_graph.edges(sourceid).get('BV') in mapping:
            # duplicated quantifier
            mapping[sourceid] = None
            continue

        sourceid = mapping.get(sourceid, sourceid)
        for label, targetid in eds_graph.edges(sourceid).items():
            targetid = mapping.get(targetid, targetid)
            if sourceid != targetid:
                edges.setdefault(sourceid, {})[label] = targetid

    eds_graph._edges = edges
    eds_graph.top = mapping.get(eds_graph.top, eds_graph.top)
    eds_graph._nodes = {node.nodeid: node for node in nodes if node.nodeid not in mapping}
    eds_graph._nodeids = list(eds_graph._nodes)


def get_pronoun_mapping(eds_graph, coreference):
    assert len(coreference) > 1
    nodes = [eds_graph.node(nodeid) for nodeid in coreference]
    named_nodes = []
    prons = []
    for node in nodes:
        label = str(node.pred)
        if label == 'pron':
            prons.append(node)
        else:
            named_nodes.append(node)

    num_labels = len(named_nodes)
    mapping = {}
    if num_labels == 0:  # random select one
        for pron in prons:
            if pron is not prons[0]:
                mapping[pron.nodeid] = prons[0].nodeid
    elif num_labels == 1:
        for pron in prons:
            mapping[pron.nodeid] = named_nodes[0].nodeid
    elif prons:  # prons is not empty
        named_spans = [node.lnk.data for node in named_nodes]
        for pron in prons:
            named_node = named_nodes[find_node_in_spans(pron, named_spans)]
            mapping[pron.nodeid] = named_node.nodeid

    return mapping


class Exporter(object):
    """TODO: this class should be move out of here """

    def __init__(self, directory):
        self.ontonotes = \
            load_ontonotes(directory,
                           # keep sentence with coreferences
                           filter_fn=lambda data: any(len(_) > 1 for _ in data['corefs'].values()),
                           ignore_regexp=re.compile('^APPOS.*'))

    def save_ontonotes(self, output_dir):
        gz_files = glob.glob('data/deepbank1.1/export/*/*.gz')

        all_graphs = {}
        for filename in gz_files:
            fields = gzip.open(filename).read().decode().strip().split('\n\n')
            match, eds_graph = eds_reader_interal(fields)
            sentence_id = match.group(1).split('.')[0]
            eds_graph.sentence = match.group(2).strip()
            eds_graph.sentence_id = sentence_id

            data = self.ontonotes.get(sentence_id)
            if data is None:
                continue
            coreferences = align_ontonote_with_eds(data, eds_graph)
            if not coreferences:
                continue
            if not check_coreferences(coreferences):
                LOGGER.warning('!!! %s intersections: %s', sentence_id, coreferences)
                continue

            all_mapping = {}
            for nodeids in coreferences:
                mapping = get_pronoun_mapping(eds_graph, nodeids)
                merge_pronouns_inplace(eds_graph, mapping)
                all_mapping.update(mapping)

            if all_mapping:
                all_graphs[sentence_id] = eds_graph, all_mapping

        LOGGER.info('exported %d sentences', len(all_graphs))
        pickle.dump(all_graphs, open_file(os.path.join(output_dir, 'ontonotes.p'), 'wb'))
        return all_graphs
