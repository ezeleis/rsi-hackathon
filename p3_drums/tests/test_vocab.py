import pytest

from p3_drums import vocab
from p3_drums.vocab import (
    BOS, EOS, MAX_IN_HITS, MAX_LEN, MAX_OUT_HITS, PAD, SEP, VOCAB_SIZE, VOICES,
    Header, Hit, decode_full, decode_output, encode,
)

H = Header(task="THIN", mode="ADD", src="NONE", pass_on=False, tempo=3)
INP = [Hit(0, 0, 0, 7), Hit(4, -3, 1, 5), Hit(16, 3, 0, 6)]
OUT = [Hit(18, 1, 2, 2), Hit(31, -1, 8, 0)]


def test_constants_match_protocol_layout():
    assert VOICES == ("kick", "snare", "hh_closed", "hh_open", "tom_low", "tom_mid", "tom_high", "crash", "ride")
    assert (MAX_IN_HITS, MAX_OUT_HITS) == (32, 16)
    assert MAX_LEN == 6 + 4 * 32 + 1 + 4 * 16 + 1
    assert len({PAD, BOS, SEP, EOS}) == 4
    assert all(0 <= t < VOCAB_SIZE for t in (PAD, BOS, SEP, EOS))


def test_encode_layout_and_length():
    toks = encode(H, INP, OUT)
    assert toks[0] == BOS
    assert toks[6 + 4 * len(INP)] == SEP
    assert toks[-1] == EOS
    assert len(toks) == 6 + 4 * 3 + 1 + 4 * 2 + 1
    assert all(0 <= t < VOCAB_SIZE and t != PAD for t in toks)


def test_round_trip_full():
    assert decode_full(encode(H, INP, OUT)) == (H, INP, OUT)


@pytest.mark.parametrize("task", ["CONT", "SPLIT", "THIN"])
@pytest.mark.parametrize("mode", ["ADD", "FULL"])
@pytest.mark.parametrize("src", ["NONE", "HUMAN", "MODEL"])
@pytest.mark.parametrize("pass_on", [False, True])
def test_round_trip_every_header_value(task, mode, src, pass_on):
    for tempo in range(8):
        h = Header(task, mode, src, pass_on, tempo)
        assert decode_full(encode(h, [], []))[0] == h


def test_round_trip_every_hit_field_value():
    hits = [Hit(s, (s % 7) - 3, s % 9, s % 8) for s in range(32)]
    assert decode_full(encode(H, hits, hits[16:]))[1:] == (hits, hits[16:])


def test_all_token_ids_are_distinct_across_fields():
    seen = set()
    for task in ("CONT", "SPLIT", "THIN"):
        for mode in ("ADD", "FULL"):
            for src in ("NONE", "HUMAN", "MODEL"):
                for p in (False, True):
                    for tempo in range(8):
                        seen.update(encode(Header(task, mode, src, p, tempo), [], [])[1:6])
    assert len(seen) == 3 + 2 + 3 + 2 + 8
    hit_toks = set()
    for s in range(32):
        hit_toks.update(encode(H, [Hit(s, (s % 7) - 3, s % 9, s % 8)], None)[6:10])
    assert len(hit_toks) == 32 + 7 + 9 + 8
    assert not (seen & hit_toks)
    assert not ({PAD, BOS, SEP, EOS} & (seen | hit_toks))
    assert VOCAB_SIZE == 4 + len(seen) + len(hit_toks)


def test_prompt_ends_after_sep_and_decodes_with_empty_output():
    toks = encode(H, INP, None)
    assert toks[-1] == SEP
    assert toks == encode(H, INP, OUT)[: len(toks)]
    assert decode_full(toks) == (H, INP, [])


def test_empty_input_and_empty_output():
    toks = encode(H, [], [])
    assert len(toks) == 8
    assert decode_full(toks) == (H, [], [])


def test_decode_output_well_formed():
    toks = encode(H, INP, OUT)
    after = toks[toks.index(SEP) + 1:]
    assert decode_output(after) == (OUT, False)
    assert decode_output([EOS]) == ([], False)


def test_decode_output_ignores_padding_after_eos():
    after = encode(H, [], OUT)[7:] + [PAD, PAD, PAD]
    assert decode_output(after) == (OUT, False)


def test_decode_output_missing_eos_is_malformed_but_keeps_complete_hits():
    after = encode(H, [], OUT)[7:-1]
    assert decode_output(after) == (OUT, True)
    assert decode_output([]) == ([], True)


def test_decode_output_drops_broken_trailing_hit():
    after = encode(H, [], OUT)[7:-1]
    assert decode_output(after[:6]) == (OUT[:1], True)           # hit cut after two tokens
    assert decode_output(after[:6] + [EOS]) == (OUT[:1], True)   # EOS in the middle of a hit


def test_decode_output_voice_where_step_expected():
    after = encode(H, [], OUT)[7:-1]
    voice_tok = after[2]
    assert decode_output(after[:4] + [voice_tok] + after[4:] + [EOS]) == (OUT[:1], True)


def test_decode_output_never_raises_on_any_token():
    for t in list(range(VOCAB_SIZE)) + [-1, VOCAB_SIZE + 5]:
        hits, malformed = decode_output([t])
        assert hits == []
        assert malformed == (t != EOS)


def test_encode_refuses_too_many_hits_and_bad_values():
    many = [Hit(i % 32, 0, i % 9, 0) for i in range(33)]
    with pytest.raises(ValueError):
        encode(H, many, [])
    with pytest.raises(ValueError):
        encode(H, [], many[:17])
    with pytest.raises(ValueError):
        encode(H, [Hit(32, 0, 0, 0)], [])
    with pytest.raises(ValueError):
        encode(H, [Hit(0, 4, 0, 0)], [])
    with pytest.raises(ValueError):
        encode(Header("NOPE", "ADD", "NONE", False, 0), [], [])


def test_decode_full_raises_on_broken_header_or_input():
    toks = encode(H, INP, OUT)
    with pytest.raises(ValueError):
        decode_full(toks[1:])
    with pytest.raises(ValueError):
        decode_full(toks[:9])          # no SEP
    assert vocab.MAX_LEN >= len(encode(H, [Hit(i, 0, 0, 0) for i in range(32)], [Hit(16 + i, 0, 1, 0) for i in range(16)]))
