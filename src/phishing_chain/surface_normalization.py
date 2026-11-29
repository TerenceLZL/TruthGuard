"""Whitespace-normalized cue matching with offsets mapped to the original text."""
import re

from .evidence import extract


def extract_normalized(text):
    characters, starts, ends = [], [], []
    for part in re.finditer(r"\s+|\S+", text):
        if part.group().isspace():
            characters.append(" ")
            starts.append(part.start())
            ends.append(part.end())
        else:
            for i in range(part.start(), part.end()):
                characters.append(text[i])
                starts.append(i)
                ends.append(i + 1)
    normalized = "".join(characters)
    nodes = extract(normalized)
    for node in nodes:
        node["source"] = "whitespace_normalized_lexical_cue_not_gold"
        for span in node["spans"]:
            first, last = starts[span["start"]], ends[span["end"] - 1]
            span.update(start=first, end=last, text=text[first:last])
    return nodes
