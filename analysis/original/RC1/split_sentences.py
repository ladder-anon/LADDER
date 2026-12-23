import ast
import re

from preflight import CONTROL

SOURCE = CONTROL / "length_content_controls.py"
module = ast.parse(SOURCE.read_text())
functions = {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}
original = ast.Module(body=[functions[name] for name in ("word_count", "truncate_at_sentence")], type_ignores=[])
namespace = {"re": re}
exec(compile(original, str(SOURCE), "exec"), namespace)
word_count = namespace["word_count"]
truncate_at_sentence = namespace["truncate_at_sentence"]
split_call = functions["truncate_at_sentence"].body[0].value
assert ast.unparse(split_call.func) == "re.split"
BOUNDARY = re.compile(ast.literal_eval(split_call.args[0]))
ABBREVIATION = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Mt|Jr|Sr|vs|etc|No|Fig|Inc|Ltd|Co|approx|e\.g|i\.e)\.|\b[A-Z]\.|(?:\b[A-Za-z]\.){2,})$",
    re.IGNORECASE,
)
CLOSED_PUNCTUATION = re.compile(r"""[.!?\u3002\uff01\uff1f]['"\u201d\u2019\)\]]+\s+(?:["\u201c\u2018(]*[A-Z0-9])""")


def spans(text):
    if not text:
        return []
    ranges = []
    start = 0
    for boundary in BOUNDARY.finditer(text):
        ranges.append((start, boundary.start()))
        start = boundary.end()
    ranges.append((start, len(text)))
    return ranges


def review_reasons(text, sentence, final):
    reasons = []
    if not final and ABBREVIATION.search(sentence):
        reasons.append("abbreviation_or_initial_before_boundary")
    if CLOSED_PUNCTUATION.search(sentence):
        reasons.append("possible_boundary_after_closing_quote_or_bracket")
    if not final and re.search(r"\d\.$", sentence) and re.match(r"\s+\d", text):
        reasons.append("numeric_boundary")
    return reasons
