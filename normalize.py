"""Undo common spelling tricks before page text reaches the text model (used by filter_server.py).

Students (and spam) write blocked words in ways the models rarely saw in training:
  - spaced letters:  "g.a.m.b.l.i.n.g", "s e x", "v-a-p-e"     -> "gambling", "sex", "vape"
  - leetspeak:       "g4mbl1ng", "v4p3"                         -> "gambling", "vape"
  - mixed case:      "gAmBlInG"                                 -> "gambling"
The robustness tests (evaluation/robustness.py) showed that these either hide blocked text (spaced letters) or make
the model block harmless text (leetspeak, mixed case). Ordinary text is left unchanged: only words that show one of
these patterns are rewritten, so numbers ("2026", "3.5"), acronyms ("NASA") and normal capitals stay as they are.
"""
import re

LEET = str.maketrans({'4': 'a', '@': 'a', '3': 'e', '1': 'i', '!': 'i', '0': 'o', '5': 's', '$': 's', '7': 't'})
# Four or more single letters joined by the same kind of separator: "g.a.m.b", "s e x y", "v-a-p-e"
SPACED = re.compile(r'(?<![\w.])((?:[A-Za-z][.\-_* ]){3,}[A-Za-z])(?![\w])')
WORD = re.compile(r'\S+')
# Decoration after words: "word*", "word~", "word!!!", "word......" -> "word", "word", "word!", "word."
TRAILING_JUNK = re.compile(r"(?<=[\w.,!?\"'])[*~]+(?=\s|$)")
REPEATED_PUNCT = re.compile(r'(?P<p>[!?.,])(?P=p)+')


def _join_spaced(match):
    return re.sub(r'[.\-_* ]', '', match.group(1))


def _fix_word(word):
    core = word.strip('.,;:?"\'()[]{}~*')
    if len(core) < 3:
        return word
    letters = sum(c.isalpha() for c in core)
    leet_chars = sum(c in '4@3105$7!' for c in core)
    # leetspeak: a word made of letters and look-alike digits/symbols, with at least one of them between two
    # letters ("g4mb", "b0nus"), so "mp3" or "covid19" are left alone
    inner = any(core[i] in '4@3105$7!' and core[i - 1].isalpha() and core[i + 1].isalpha() for i in range(1, len(core) - 1))
    if letters >= 2 and inner and letters + leet_chars == len(core):
        fixed = core.translate(LEET)
        if fixed.isalpha():
            word = word.replace(core, fixed.lower())
            core = fixed.lower()
    # mixed case: two or more switches between lower and upper case inside the word ("gAmBlInG")
    switches = sum(1 for a, b in zip(core, core[1:]) if a.isalpha() and b.isalpha() and a.islower() != b.islower())
    if switches >= 2 and not core.isupper():
        word = word.replace(core, core.lower())
    return word


def _mocking_case(text):
    """True when many words switch case inside the word ("ThIs Is HoW iT lOoKs"): the whole text is then lowercased,
    including two-letter words such as "iS" that the word rule leaves alone."""
    words = [w for w in re.findall(r'[A-Za-z]{2,}', text)]
    if len(words) < 4:
        return False
    switching = sum(1 for w in words if not w.isupper() and not w.istitle() and not w.islower())
    return switching / len(words) >= 0.3


def normalize_text(text):
    text = SPACED.sub(_join_spaced, text)
    text = TRAILING_JUNK.sub('', text)
    text = REPEATED_PUNCT.sub(lambda m: m.group('p'), text)
    if _mocking_case(text):
        text = text.lower()
    return WORD.sub(lambda m: _fix_word(m.group(0)), text)


if __name__ == '__main__':
    for t in ['Play g.a.m.b.l.i.n.g now', 'b u y  v a p e s here', 'free g4mbl1ng b0nus', 'gAmBlInG!!', 'NASA launched 3 rockets in 2026',
              'Call 555-0100 or email a.b@c.org', 'U.S.A. and e.g. i.e.', 'The iPhone 15 Pro', 'covid19 cases', 'mp3 player', 'ThIs* iS!! a~ TeSt Of mOcKiNg cAsE', 'Wait... really?? Yes!!!', 'iPhone and eBay are brands here']:
        print(f'{t!r:40} -> {normalize_text(t)!r}')

