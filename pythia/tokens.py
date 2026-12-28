"""Kinds of held-out tokens, for the analysis of what small models give up (PREREG.md, Addendum H).

Every predicted token gets exactly one kind, in this order of priority:
  copy      the (previous token, token) pair already occurred earlier in the same sequence
  number    the token contains a digit
  piece     a word piece: no leading space, starts with a letter, and the previous token ends in a letter or digit
  name      starts a word with a capital letter, not at the start of a sentence ("I" excluded)
  function  starts a word that is a closed-class English word (list below)
  word      any other token that starts a word and contains a letter
  symbol    everything else (punctuation, whitespace, code symbols, byte fragments)
Knowledge = name + number. Skills = copy + piece + function. Other = word + symbol.
"""
import glob

import numpy as np

KINDS = ["copy", "number", "piece", "name", "function", "word", "symbol"]
GROUP = {"copy": "skill", "piece": "skill", "function": "skill", "name": "knowledge", "number": "knowledge",
         "word": "other", "symbol": "other"}
FUNCTION_WORDS = set("""a an the this that these those some any no every each either neither all both half
much many more most few fewer less least several such what which whose whatever whichever
i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its itself
we us our ours ourselves they them their theirs themselves one ones who whom someone somebody something
anyone anybody anything everyone everybody everything nobody nothing none other others another
be am is are was were been being have has had having do does did doing done
will would shall should can could may might must ought
not nor and or but so yet if then else than because since although though while whereas unless until
when whenever where wherever why how whether as
of in on at by for with about against between into through during before after above below to from up down
out off over under again further once upon within without along across behind beyond near among around
toward towards via per like unlike onto
here there now very too also just only even still already ever never always often sometimes""".split())


def tokenizer():
    from tokenizers import Tokenizer
    from common import CACHE
    paths = glob.glob(str(CACHE / "tok" / "**" / "tokenizer.json"), recursive=True)
    if paths:
        return Tokenizer.from_file(paths[0])
    import data
    return data.tokenizer()


def classify(prev, cur, copyable):
    """Kind of the token `cur` (decoded text) after the token `prev` (decoded text, None at a document start)."""
    if copyable:
        return "copy"
    if any(c.isdigit() for c in cur):
        return "number"
    stripped = cur.strip()
    has_letter = any(c.isalpha() for c in cur)
    starts_space = cur[:1] in (" ", "\t")
    prev_end = prev[-1:] if prev else ""
    if not starts_space and cur[:1].isalpha() and prev_end and (prev_end.isalpha() or prev_end.isdigit()):
        return "piece"
    word_start = has_letter and (starts_space or not prev or prev_end.isspace() or not prev_end.isalnum())
    if not word_start:
        return "symbol"
    sentence_start = (not prev) or ("\n" in prev) or prev.rstrip()[-1:] in (".", "!", "?") or prev.strip() == ""
    first = stripped[:1]
    if first.isupper() and not sentence_start and stripped != "I":
        return "name"
    if stripped.lower() in FUNCTION_WORDS:
        return "function"
    return "word"


def kinds(tokens, copyable, eos=0):
    """tokens: (S, L) ids; copyable: (S * (L-1),) booleans from analyse.copyable. Returns (S * (L-1),) kind names."""
    tok = tokenizer()
    vocab_text = {}

    def text(i):
        if i not in vocab_text:
            vocab_text[i] = tok.decode([int(i)])
        return vocab_text[i]

    S, L = tokens.shape
    out = np.empty(S * (L - 1), dtype=object)
    k = 0
    for s in range(S):
        for j in range(1, L):
            p = None if tokens[s, j - 1] == eos else text(tokens[s, j - 1])
            out[k] = classify(p, text(tokens[s, j]), bool(copyable[k]))
            k += 1
    return out
