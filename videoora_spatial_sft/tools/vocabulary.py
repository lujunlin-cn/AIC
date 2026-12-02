"""Data-independent output-only vocabulary selection. Input IDs stay unchanged."""
import hashlib
import json
from pathlib import Path

OUTPUT_ROWS = 147456
FULL_VOCAB = 248320


def select(path):
    raw = Path(path).read_bytes()
    tokenizer = json.loads(raw)
    vocab = tokenizer['model']['vocab']
    assert len(vocab) == 248044 and set(vocab.values()) == set(range(248044))
    base = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codepoints = base[:]
    missing = [b for b in range(256) if b not in base]
    inverse = {chr(c): b for b, c in zip(base + missing, codepoints + list(range(256, 256 + len(missing))))}
    # Preserve every ASCII token, including all English, digits, punctuation and
    # JSON tokens. Preserve all incomplete byte fragments so no byte is lost.
    mandatory = set(range(len(vocab), FULL_VOCAB))
    counts = {'ascii': 0, 'byte_fragment': 0, 'other': 0}
    for token, token_id in vocab.items():
        try:
            value = bytes(inverse[c] for c in token).decode('utf-8')
        except (KeyError, UnicodeDecodeError):
            mandatory.add(token_id)
            counts['byte_fragment'] += 1
        else:
            if value.isascii():
                mandatory.add(token_id)
                counts['ascii'] += 1
            else:
                counts['other'] += 1
    assert len(mandatory) <= OUTPUT_ROWS
    # No competition predictions, public labels, or generated outputs choose
    # these rows. Fill the fixed budget by original tokenizer ID order.
    keep = set(mandatory)
    for token_id in range(FULL_VOCAB):
        if len(keep) == OUTPUT_ROWS:
            break
        keep.add(token_id)
    ids = sorted(keep)
    assert len(ids) == OUTPUT_ROWS
    return ids, {'tokenizer_sha256': hashlib.sha256(raw).hexdigest(),
                 'categories': counts, 'mandatory_rows': len(mandatory),
                 'output_rows': OUTPUT_ROWS, 'input_rows': FULL_VOCAB,
                 'selection': 'all ASCII + UTF8 fragments + special/padding IDs; fill by ascending original ID',
                 'used_test_data': False, 'used_training_or_validation_labels': False}


if __name__ == '__main__':
    import sys
    ids, report = select(sys.argv[1])
    destination = Path(sys.argv[2])
    destination.write_text(json.dumps({'ids': ids, 'selection': report}, separators=(',', ':')) + '\n')
    print(json.dumps(report))
