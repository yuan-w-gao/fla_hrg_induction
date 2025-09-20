import re
from typing import List, Tuple, Union
from dataclasses import dataclass
from collections import defaultdict, Counter
import os
import pickle
import json
import sys
from pathlib import Path

from delphin.codecs import mrsjson, edsjson
from delphin import eds, mrs
from delphin.codecs import eds as eds_codecs


@dataclass
class Node:
    type: str
    content: str
    span: (int, int)
    lexical_term: str = " "
    children: List['Node'] = None

    def __post_init__(self):
        if self.children is None:
            self.children = []


def parse_node(line):
    if not line:
        return None
    current_line = line.strip()
    if not current_line:
        return None

    # tokens =  re.split(r'\s+', current_line)
    tokens = re.findall(r'"[^"]*"|[^\s"]+', current_line)
    # tokens = [token.strip('"') for token in re.findall(r'"[^"]*"|[^\s"]+', current_line)]
    # if(tokens[0] == "all of a sudden"):
    #     print("here")

    if tokens[0].startswith('"'):
        c = tokens[0].strip('"').replace('^', '')
        c = c.replace(" ", "*")
        node = Node(type="LEXICAL", content=c, span=(0, 0))
    elif len(tokens) == 1:
        cont = tokens[0].lower().replace('^', '')
        node = Node(type="ROOT", content=cont, span=(0, 0), children=[])
    # elif len(tokens) == 2:
    #     c = tokens[0].strip('"').replace('^', '')
    #     node = Node(type="LEXICAL", content=c, span=(0, 0))
    else:
        assert (len(tokens) == 5)
        node_label = tokens[1].lower()
        start = int(tokens[3])
        end = int(tokens[4])
        if '@' in node_label:
            node_type = 'LEXICAL_RULE'
            cont = node_label.split('@')[1].replace('^', '')
            lexical_term = node_label.split('@')[0].split('_')[0]
            # cont = label
        else:
            node_type = 'NORMAL'
            cont = node_label
            lexical_term = ""

        node = Node(type=node_type, content=cont, span=(start, end), lexical_term=lexical_term)

    return node


def update_node_type(node):
    if node.type == "NORMAL":
        if len(node.children) == 1:
            child = node.children[0]
            if child.type == "LEXICAL":
                word = child.content
                node.type = 'LEXICAL_RULE'
                node.lexical_term = word
                return

    for child in node.children:
        update_node_type(child)


def update_spans(node, sentence, position=0):
    if node.type == "LEXICAL_RULE":
        assert (len(node.children) == 1)
        child = node.children[0]
        assert (child.type == "LEXICAL")
        assert (len(child.children) == 0)
        lex_term = child.content

        start_pos = position
        end_pos = start_pos + len(child.content)

        if 'pct' in node.content:
            start_pos = position - 1
            end_pos = start_pos + len(child.content)

        if child.content in sentence:
            str_start = sentence.find(child.content)
            if str_start != start_pos:
                print("something is not right")
            else:
                sentence = sentence[end_pos-1:]

        child.span = (start_pos, end_pos)
        node.span = (start_pos, end_pos)

        position = end_pos + 1

        rule_lex = node.lexical_term
        child_lex = child.content

        if rule_lex != child_lex:
            node.lexical_term = child_lex

    elif node.type == "NORMAL":
        pass

    for child in node.children:
        position = update_spans(child, sentence, position)

    return position

def update_spans_new(node, sentence, position=0, used_positions=None):
    if used_positions is None:
        used_positions = set()

    space_flag = False

    if node.type == "LEXICAL_RULE":
        assert (len(node.children) == 1)
        child = node.children[0]
        assert (child.type == "LEXICAL")
        assert (len(child.children) == 0)

        content = child.content.lower().replace("’", "'").replace(" '", "'").replace("*", " ")
        # content = child.content.lower().replace("’", "'").replace(" '", "'")
        if " " in content:
            space_flag = True
        search_start = 0
        all_positions = []

        # Try exact match first
        while True:
            found_pos = sentence.find(content, search_start)
            if found_pos == -1:
                break
            all_positions.append(found_pos)
            search_start = found_pos + 1

        # If no matches found and contains space before apostrophe, try without that space
        if not all_positions and " '" in content:
            normalized = content.replace(" '", "'")
            search_start = 0
            while True:
                found_pos = sentence.find(normalized, search_start)
                if found_pos == -1:
                    break
                all_positions.append(found_pos)
                search_start = found_pos + 1
                content = normalized  # Use the normalized version for span calculation

        if all_positions:
            valid_pos = None
            for pos in sorted(all_positions):
                if pos >= position and pos not in used_positions:
                    valid_pos = pos
                    break

            if valid_pos is None and not any(pos in used_positions for pos in all_positions):
                valid_pos = all_positions[0]

            if valid_pos is not None:
                used_positions.add(valid_pos)

                start_pos = valid_pos
                end_pos = start_pos + len(content)

                child.span = (start_pos, end_pos)
                node.span = (start_pos, end_pos)

                position = end_pos

                rule_lex = node.lexical_term
                child_lex = child.content
                if rule_lex != child_lex:
                    node.lexical_term = child_lex
            else:
                print(f"Could not find unused occurrence of '{content}' around position {position}")
        else:
            print(f"Could not find '{content}' in sentence")

    elif node.type == "NORMAL":
        pass

    min_span = float('inf')
    max_span = -1
    children_flag = False
    for child in node.children:
        children_flag, new_position = update_spans_new(child, sentence, position, used_positions)
        position = max(position, new_position)

        if hasattr(child, 'span'):
            min_span = min(min_span, child.span[0])
            max_span = max(max_span, child.span[1])

    if node.type == "NORMAL" and node.children:
        if min_span != float('inf') and max_span != -1:
            node.span = (min_span, max_span)

    return (space_flag or children_flag), position



def serialize_tree(node):
    # Determine the content based on the node type
    if node.type in ("NORMAL", "ROOT"):
        content = node.content
        children_serialized = ' '.join(serialize_tree(child) for child in node.children)
    elif node.type == "LEXICAL_RULE" and node.children:
        # Use the span from the first child for the LEXICAL_RULE
        start_pos, end_pos = node.children[0].span

        content = f"{node.content} {node.lexical_term}#__#[{start_pos},{end_pos}]"

        # content = f"{node.content}#__#[{start_pos},{end_pos}]"
        children_serialized = None
    else:
        content = ''
        children_serialized = None

    # Recursively serialize each child

    # Format the current node with its children
    if children_serialized:
        return f" ({content.replace('^', '')} {children_serialized.replace('^', '')})"
    else:
        return f" ({content.replace('^', '')})"


def parse_tree(bracketed_str):
    stack = []
    root = None

    lines = tokenize(bracketed_str)
    lines = [s for s in lines if not s.isdigit()]

    for line in lines:
        if line == '(':
            continue
        elif line == ')':
            if stack:
                stack.pop()
        else:
            node = parse_node(line)
            if stack:
                stack[-1].children.append(node)
            else:
                root = node
            stack.append(node)

    return root


def tokenize(text):
    # First split by newlines
    lines = [line.strip() for line in text.split('\n') if line.strip()]

    # Then process each line to separate parentheses
    tokens = []
    for line in lines:
        current = ''
        for char in line:
            if char in '()':
                if current:  # Save accumulated characters
                    tokens.append(current)
                    current = ''
                tokens.append(char)  # Save parenthesis as its own token
            else:
                current += char
        if current:  # Save any remaining characters
            tokens.append(current)

    return tokens


class TreeParser:
    def __init__(self):
        self.unary_rules = set()

    def find_unary_rules(self, node: Node) -> None:
        if node is None:
            return

        if len(node.children) == 1 and node.type != "LEXICAL_RULE":
            self.unary_rules.add((node.content, node.children[0].content))

        for child in node.children:
            self.find_unary_rules(child)

    def return_unary_rules(self) -> set:
        return self.unary_rules

    def reset(self):
        self.unary_rules = set()

def transform_tree(text, sentence):
    # pattern = r'"token \[.*?\]"'
    # res = re.sub(pattern, '', tree_string)
    # res = re.sub(r'^\d+$\n?', '', res, flags=re.MULTILINE).strip()
    res = re.sub(r'\d+\s+"token\s*\[.*?\]"', '', text, flags=re.MULTILINE).strip()
    tree = parse_tree(res)
    update_node_type(tree)
    flag, post = update_spans_new(tree, sentence)
    serialized = serialize_tree(tree)
    return flag, f"(ROOT (root_strict {serialized}))"


args = sys.argv[1:]

parsed_json_file = args[0]
deepbank_file = args[1]
export_dir = args[2]
java_out_dir = args[3]
# dir_name = args[4]
# select_num = int(args[5])

select_num = 5000

with open(deepbank_file, 'r') as f:
    deep_bank = f.read()

fields = deep_bank.split('\n\n')

with open(parsed_json_file, 'r') as f:
    parsed = json.load(f)

# export_all = os.path.join(export_dir, dir_name)
# export_select = os.path.join(export_dir, f"{dir_name}_selected{select_num}")
# java_all = os.path.join(java_out_dir, dir_name)
# java_select = os.path.join(java_out_dir, f"{dir_name}_selected{select_num}")
# Path(export_all).mkdir(parents=True, exist_ok=True)
# Path(export_select).mkdir(parents=True, exist_ok=True)


trees_java = []
sentences = []
exports = []
# trees_java_all = []
# # parses_1000 = parses[:1000]
# if len(parsed) > 5000:
#     parsed = parsed[:5000]

for i, p in enumerate(parsed):
    if p['parse_successful']:
        mrs_s = p['parses'][0]['mrs']
        tree_s = p['parses'][0]['deriv']
        sentence = p['sentence'].replace("’", "'")

        space_flag, tree_java = transform_tree(tree_s, sentence.lower())
        # trees_java_all.append(f"#{i}\n{tree_java}")
        # if not space_flag:

        mrs_o = mrsjson.decode(mrs_s)
        eds_s = eds_codecs.encode(eds.from_mrs(mrs_o))
    # eds_s = p['parses'][0]['eds']


        fields[1] = f"[{i}] (1 of 1) " + "{1} `" + sentence + "'"
        fields[4] = tree_s
        fields[7] = eds_s

        # sentences.append(sentence)
        # exports.append((f"[{i}] (1 of 1) " + "{1} `" + sentence + "'", tree_s, eds_s ))
        trees_java.append(f"#{i}\n{tree_java}")

        with open(os.path.join(export_dir, str(i)), 'w') as f:
            f.write('\n\n'.join(fields))
# results, stats, sorted = analyze_sentence_problems(sentences)
# sentences_selected = [sentences[i] for i in sorted][:select_num]
# trees_java_s = [trees_java[i] for i in sorted][:select_num]
# trees_java_s = [f"#{i}\n{trees_java_s[i]}" for i in range(len(trees_java_s))]
# export_s = [exports[i] for i in sorted][:select_num]

# for i in range(select_num):
#     fields[1] = export_s[i][0]
#     fields[4] = export_s[i][1]
#     fields[7] = export_s[i][2]
#     with open(os.path.join(export_dir, str(i)), 'w') as f:
#         f.write('\n\n'.join(fields))

with open(java_out_dir, 'w') as f:
    f.write('\n'.join(trees_java))


# with open(java_all, "w") as f:
#     f.write('\n'.join(trees_java_all))
