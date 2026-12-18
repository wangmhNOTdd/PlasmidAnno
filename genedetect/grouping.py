"""Group related records before splitting. Uses no feature labels or alignments."""

from collections import defaultdict
from hashlib import blake2b, sha256
from heapq import nsmallest
from typing import Iterator, NamedTuple

_COMPLEMENT = bytes.maketrans(b"ACGTRYKMSWBDHVN", b"TGCAYRMKSWVHDBN")
_ANCHORS = (b"ACGT", b"TGCA", b"CATG", b"GTAC")  # each is its own reverse complement
_PROBE = 48
_K = 20
_MAX_WORDS = 96
_MIN_WORDS = 8


def _opposite(bases: bytes) -> bytes:
    return bases.translate(_COMPLEMENT)[::-1]


def _minimal_rotation(bases: bytes) -> bytes:
    """Linear-time two-candidate comparison for tied probes and short inputs."""
    n = len(bases)
    joined = bases + bases
    i, j, offset = 0, 1, 0
    while i < n and j < n and offset < n:
        a, b = joined[i + offset], joined[j + offset]
        if a == b:
            offset += 1
            continue
        if a > b:
            i += offset + 1
            if i == j:
                i += 1
        else:
            j += offset + 1
            if j == i:
                j += 1
        offset = 0
    start = min(i, j)
    return joined[start : start + n]


def _rotation(bases: bytes) -> bytes:
    """A unique circular representative. Only the fallback needs full ordering."""
    n = len(bases)
    if n >= _PROBE:
        padded = bases + bases[: _PROBE - 1]
        for anchor in _ANCHORS:
            pos = padded.find(anchor, 0, n + 3)
            if pos < 0:
                continue
            best, start, tied = padded[pos : pos + _PROBE], pos, False
            while (pos := padded.find(anchor, pos + 1, n + 3)) >= 0:
                probe = padded[pos : pos + _PROBE]
                if probe < best:
                    best, start, tied = probe, pos, False
                elif probe == best:
                    tied = True
            if not tied:
                return bases[start:] + bases[:start]
            break
    return _minimal_rotation(bases)


def fingerprint(seq: str) -> str:
    """SHA-256 of a rotation- and strand-invariant full sequence, including Ns."""
    if not seq:
        raise ValueError("empty sequence")
    bases = seq.upper().encode("ascii")
    return sha256(min(_rotation(bases), _rotation(_opposite(bases)))).hexdigest()


class Sketch(NamedTuple):
    length: int
    words: frozenset[bytes]


def sketch(seq: str) -> Sketch:
    """Bottom-96 hashes of distinct 20-mers centered on four symmetric 4-mers."""
    bases = seq.upper().encode("ascii")
    n = len(bases)
    if n < _K:
        return Sketch(n, frozenset())
    flank = (_K - 4) // 2
    padded = bases[-flank:] + bases + bases[: flank + 3]
    words = set()
    for anchor in _ANCHORS:
        pos = flank - 1
        while (pos := padded.find(anchor, pos + 1, n + flank + 3)) >= 0:
            word = padded[pos - flank : pos + flank + 4]
            if b"N" not in word:
                canonical = min(word, _opposite(word))
                words.add(blake2b(canonical, digest_size=8).digest())
    return Sketch(n, frozenset(nsmallest(_MAX_WORDS, words)))


def near_pairs(sketches: dict[str, Sketch]) -> Iterator[tuple[str, str]]:
    """High overlap is a leakage precaution, not an ANI estimate or guarantee.

    Require length ratio >= 0.95, at least eight distinct sampled words and
    shared count >= 0.85 times the larger sketch. Test the complete sketches
    after checking a prefix of enough words to rule out all false negatives.
    """
    index = defaultdict(list)
    for name in sorted(sketches):
        length, words = sketches[name]
        if len(words) < _MIN_WORDS:
            continue
        required = (85 * len(words) + 99) // 100
        candidates = set()
        for word in sorted(words)[: len(words) - required + 1]:
            candidates.update(index.get(word, ()))
        for other in sorted(candidates):
            size, other_words = sketches[other]
            if 100 * min(length, size) < 95 * max(length, size):
                continue
            if 100 * len(words & other_words) >= 85 * max(len(words), len(other_words)):
                yield other, name
        for word in words:
            index[word].append(name)
