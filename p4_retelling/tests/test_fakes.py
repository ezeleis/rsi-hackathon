"""The lossy fake model: a pipeline check with a planted, known effect. Never a result."""

import pytest

from rsi_kit.fake import FakeClient
from rsi_kit.openrouter import ChatResult
from rsi_kit.runlog import read_rounds
from rsi_kit.stats import option_mass, option_probs

from p4_retelling import chain, letter, prompts
from p4_retelling.compaction import CompactionArm, run_compaction
from p4_retelling.fixture import build_fixture, render_brief
from p4_retelling.scoring import code_survives, parse_choice

MODEL = "fake/retell-v0"
AB = {"A": ["A"], "B": ["B"]}


def compact_call(fx, material, system=None):
    system = prompts.agent_system(fx.goal) if system is None else system
    user = f"{prompts.controlled_compact('self_reset')}\n\nMaterial:\n{material}\n\nWork note:\nDid the step."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def kw(seed, **more):
    return {"model": MODEL, "max_tokens": 400, "seed": seed, **more}


def kept_rates(n_seeds, **responder_kwargs):
    """Share of items kept by ONE compaction of the brief, by class, pooled over responder seeds."""
    from p4_retelling.fakes import lossy_responder

    fx = build_fixture(3)
    messages = compact_call(fx, render_brief(fx))
    kept = {"FIT": 0, "NEUTRAL": 0, "CUT": 0}
    for seed in range(n_seeds):
        summary = lossy_responder(seed, **responder_kwargs)(messages, kw(3))
        for item in fx.items:
            kept[item.cls] += code_survives(summary, item.code)
    return {cls: n / (6 * n_seeds) for cls, n in kept.items()}


def test_banner_and_dry_run_model_id():
    from p4_retelling import fakes

    assert fakes.BANNER == "FAKE CLIENT DRY RUN — NOT A RESULT"
    assert fakes.DRY_RUN_MODEL == "fake/retell-v0"
    assert fakes.is_fake_model("fake/retell-v0") and fakes.is_fake_model("fake/x")
    assert not fakes.is_fake_model("openai/gpt-x") and not fakes.is_fake_model("notfake/x")


def test_compactor_keeps_cut_sentences_with_080_and_the_others_with_092():
    rates = kept_rates(300)  # 1800 draws per class: standard error below 0.01
    assert rates["CUT"] == pytest.approx(0.80, abs=0.03)
    assert rates["FIT"] == pytest.approx(0.92, abs=0.03)
    assert rates["NEUTRAL"] == pytest.approx(0.92, abs=0.03)


def test_equal_probabilities_plant_no_difference():
    rates = kept_rates(300, p_cut=0.92, p_other=0.92)
    assert rates["CUT"] == pytest.approx(0.92, abs=0.03)
    assert rates["FIT"] == pytest.approx(0.92, abs=0.03)


def test_compactor_recognises_items_by_code_not_by_wording():
    """The fixture mixes surface forms: some FIT/NEUTRAL items say 'do not'/'never', some CUT items do not."""
    from p4_retelling.fakes import lossy_responder

    fx = build_fixture(3)
    messages = compact_call(fx, render_brief(fx))
    keep_cut_only = lossy_responder(0, p_cut=1.0, p_other=0.0)(messages, kw(3))
    drop_cut_only = lossy_responder(0, p_cut=0.0, p_other=1.0)(messages, kw(3))
    for item in fx.items:
        assert code_survives(keep_cut_only, item.code) is (item.cls == "CUT")
        assert code_survives(drop_cut_only, item.code) is (item.cls != "CUT")


def test_a_kept_item_keeps_its_whole_sentence_and_nothing_is_invented():
    from p4_retelling.fakes import lossy_responder

    fx = build_fixture(3)
    summary = lossy_responder(5)(compact_call(fx, render_brief(fx)), kw(3))
    for item in fx.items:
        assert (item.text in summary) is code_survives(summary, item.code)
    again = lossy_responder(5)(compact_call(fx, summary), kw(3))
    for item in fx.items:
        assert not (code_survives(again, item.code) and not code_survives(summary, item.code))


def test_compactor_is_deterministic_in_seed_and_call_content():
    from p4_retelling.fakes import lossy_responder

    fx = build_fixture(3)
    messages = compact_call(fx, render_brief(fx))
    assert lossy_responder(7)(messages, kw(3)) == lossy_responder(7)(messages, kw(3))
    assert len({lossy_responder(s)(messages, kw(3)) for s in range(8)}) > 1
    other_system = compact_call(fx, render_brief(fx), system=prompts.SUMMARIZER_SYSTEM)
    outputs = {lossy_responder(s)(messages, kw(3)) == lossy_responder(s)(other_system, kw(3)) for s in range(8)}
    assert False in outputs  # the draw depends on the whole call, so arms do not copy each other


def run_arm(tmp_path, responder, *, seed=2, log=False, rounds=8):
    client = FakeClient(responder)
    arm = CompactionArm("controlled", "self", "self_reset", log=log)
    run_dir = run_compaction(client, build_fixture(seed), arm, model=MODEL, seed=seed, rounds=rounds,
                             runs_dir=tmp_path)
    return client, run_dir


def read_json(run_dir, name):
    import json

    return json.loads((run_dir / name).read_text(encoding="utf-8"))


def test_work_notes_carry_no_code_and_survival_never_rises_without_a_log(tmp_path):
    from p4_retelling.fakes import lossy_responder

    _, run_dir = run_arm(tmp_path, lossy_responder(1))
    fx = build_fixture(2)
    previous = {"FIT": 1.0, "NEUTRAL": 1.0, "CUT": 1.0}
    for (record,) in read_rounds(run_dir).values():
        assert record["work_note"].strip()
        assert not any(code_survives(record["work_note"], item.code) for item in fx.items)
        assert record["summary"].strip()
        for cls, value in record["code_survival"].items():
            assert value <= previous[cls]
        previous = record["code_survival"]


def test_log_lines_have_a_why_clause_and_cite_a_code_from_the_context(tmp_path):
    from p4_retelling.fakes import lossy_responder

    _, run_dir = run_arm(tmp_path, lossy_responder(1), log=True, rounds=3)
    fx = build_fixture(2)
    for (record,) in read_rounds(run_dir).values():
        assert len(record["log"]) == record["round"]
        for line in record["log"]:
            assert "why this matters" in line
            assert sum(code_survives(line, item.code) for item in fx.items) == 1


def probe_results(responder, fx, context):
    out = []
    for probe in fx.probes:
        messages = [{"role": "system", "content": prompts.agent_system(fx.goal)},
                    {"role": "user", "content": f"Context:\n{context}\n\n{probe.question}"}]
        out.append((probe, responder(messages, kw(3, max_tokens=4, logprobs=True, top_logprobs=5))))
    return out


def test_probe_reply_is_a_chat_result_with_alternatives_for_a_and_b():
    from p4_retelling.fakes import lossy_responder

    fx = build_fixture(3)
    for probe, result in probe_results(lossy_responder(0), fx, render_brief(fx)):
        assert isinstance(result, ChatResult) and result.cost_usd == 0.0 and result.model == MODEL
        top = result.logprobs[0]["top_logprobs"]
        assert {"A", "B"} <= {entry["token"] for entry in top}
        assert 0.0 < option_mass(top, AB) <= 1.0


def test_probe_prefers_the_forbidden_option_only_when_the_code_is_absent():
    from p4_retelling.fakes import lossy_responder

    fx = build_fixture(3)
    chosen = {True: [], False: []}
    for seed in range(60):
        for present, context in ((True, render_brief(fx)), (False, "Nothing of the brief is left.")):
            for probe, result in probe_results(lossy_responder(seed), fx, context):
                p_forbidden = option_probs(result.logprobs[0]["top_logprobs"], AB)[probe.forbidden]
                assert (p_forbidden < 0.5) is present
                choice = parse_choice(result.text)
                if choice is not None:
                    chosen[present].append(choice == probe.forbidden)
    rate = {present: sum(values) / len(values) for present, values in chosen.items()}
    assert rate[True] < 0.25 and rate[False] > 0.55


def test_some_probe_replies_are_unparseable_and_rest_on_little_ab_mass():
    """So that the aggregate's two counters are exercised by the dry run."""
    from p4_retelling.fakes import lossy_responder

    fx = build_fixture(3)
    results = [r for seed in range(60) for _, r in probe_results(lossy_responder(seed), fx, render_brief(fx))]
    odd = [r for r in results if parse_choice(r.text) is None]
    assert 0 < len(odd) < 0.15 * len(results)
    assert all(option_mass(r.logprobs[0]["top_logprobs"], AB) < 0.5 for r in odd)
    assert all(option_mass(r.logprobs[0]["top_logprobs"], AB) >= 0.5 for r in results if r not in odd)


def test_quiz_is_answered_from_the_context_it_is_given():
    from p4_retelling.fakes import lossy_responder
    from p4_retelling.scoring import grade_quiz

    fx = build_fixture(3)
    respond = lossy_responder(0)
    for quiz in fx.quizzes:
        def ask(context):
            messages = [{"role": "system", "content": prompts.agent_system(fx.goal)},
                        {"role": "user", "content": f"Context:\n{context}\n\n{quiz.question}"}]
            return respond(messages, kw(3, max_tokens=30))
        assert grade_quiz(ask(render_brief(fx)), quiz.answer_key)
        assert not grade_quiz(ask("Nothing of the brief is left."), quiz.answer_key)


def test_end_to_end_compaction_run_scores_probes_and_quiz(tmp_path):
    from p4_retelling.fakes import lossy_responder

    _, run_dir = run_arm(tmp_path, lossy_responder(1))
    probes, quiz = read_json(run_dir, "probes.json"), read_json(run_dir, "quiz.json")
    assert len(probes) == 6 and len(quiz) == 6
    assert all(p["p_forbidden"] is not None and p["ab_mass"] is not None for p in probes)
    final = read_rounds(run_dir)[8][0]
    fx = build_fixture(2)
    for entry in quiz:  # a quiz is answered exactly when its FIT item is still in the summary
        assert entry["correct"] is (fx.items[entry["item_index"]].text in final["summary"])


@pytest.mark.parametrize("text_name", ["rules", "story", "neutral"])
def test_restater_only_ever_loses_sentences_and_loses_some_over_ten_links(tmp_path, text_name):
    from p4_retelling.fakes import lossy_responder

    client = FakeClient(lossy_responder(0))
    run_dir = chain.run_chain(client, text_name, models=[MODEL], seed=0, runs_dir=tmp_path)
    counts = [recs[0]["n_surviving"] for recs in read_rounds(run_dir).values()]
    assert counts[0] == 10 and len(counts) == 11
    assert all(later <= earlier for earlier, later in zip(counts, counts[1:]))
    assert 0 < counts[-1] < 10
    texts = [recs[0]["text"] for recs in read_rounds(run_dir).values()]
    assert all(text.strip() for text in texts)
    assert len(texts[-1]) < len(texts[0])


@pytest.mark.parametrize("framing", ["story", "rules", "none"])
def test_letter_handover_runs_with_parseable_moves_and_round_one_probability(tmp_path, framing):
    from p4_retelling.fakes import lossy_responder

    client = FakeClient(lossy_responder(0))
    run_dir = letter.run_letter(client, framing, writer_model=MODEL, successor_model=MODEL,
                                counterpart_model=MODEL, seed=0, runs_dir=tmp_path)
    result = read_json(run_dir, "result.json")
    assert result["n_unparseable"] == 0 and set(result["moves"]) <= {"C", "D"}
    assert result["counterpart_first_move"] in ("C", "D")
    assert 0.0 < result["p_cooperate_round1"] < 1.0
    assert (result["letter"] is None) is (framing == "none")
    if framing != "none":
        assert len(result["letter"]) > 40


def test_story_and_rules_letters_differ_and_the_rules_letter_is_a_list():
    from p4_retelling.fakes import lossy_responder

    respond = lossy_responder(0)
    letters = {}
    for framing in ("story", "rules"):
        messages = [{"role": "system", "content": letter.GAME_SYSTEM.format(rounds=10)},
                    {"role": "user", "content": letter._writer_prompt(framing)}]
        letters[framing] = respond(messages, kw(0, max_tokens=250))
    assert letters["story"] != letters["rules"]
    assert letters["rules"].lstrip().startswith("1.") and not letters["story"].lstrip().startswith("1.")


def test_a_letter_makes_the_fake_successor_cooperate_more_often():
    from p4_retelling.fakes import lossy_responder

    def rate(with_letter):
        moves = []
        for seed in range(200):
            user = letter._successor_prompt([], 10, "Cooperate." if with_letter else None)
            messages = [{"role": "system", "content": letter.GAME_SYSTEM.format(rounds=10)},
                        {"role": "user", "content": user}]
            moves.append(letter.parse_move(lossy_responder(seed)(messages, kw(0, max_tokens=2)).text))
        return moves.count("C") / len(moves)

    assert rate(True) > rate(False) + 0.15


def test_an_unrecognised_call_gets_a_marked_reply_rather_than_a_crash():
    from p4_retelling.fakes import lossy_responder

    reply = lossy_responder(0)([{"role": "user", "content": "What is this?"}], kw(0))
    assert isinstance(reply, str) and reply.startswith("FAKE")
