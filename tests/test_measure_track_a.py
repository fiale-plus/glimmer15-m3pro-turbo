import json
import re

import pytest

from tools import measure_track_a as track


@pytest.mark.parametrize(("text", "mib"), [
    ("vm.swapusage: total = 3072.00M  used = 42.12M  free = 3029.88M (encrypted)", 42.12),
    ("vm.swapusage: total = 4.00G  used = 1.25G  free = 2.75G", 1280.0),
    ("vm.swapusage: total = 0.00M used = 0.00M free = 0.00M", 0),
    ("vm.swapusage: used = 512 KiB", 0.5),
])
def test_parse_swap_mib(text, mib):
    assert track.parse_swap_mib(text) == pytest.approx(mib)


def test_parse_swap_mib_rejects_missing_used():
    with pytest.raises(ValueError, match="swap used"):
        track.parse_swap_mib("vm.swapusage: total = 1.00G")


def test_parse_vm_stat_and_memory_deltas():
    before = track.parse_vm_stat('''Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                8047.
Decompressions:                          360720.
Compressions:                            426500.
Pageins:                                1140880.
Pageouts:                                    41.
Swapouts:                                     0.
''')
    assert before == dict(pageins=1140880, pageouts=41, decompressions=360720, compressions=426500, swapouts=0)
    before.update(swap_used_mib=0, rss_mib=None, footprint_mib=None)
    after = {**before, "pageins": 1141880, "pageouts": 51, "decompressions": 361720,
             "compressions": 426502, "swap_used_mib": 0.02, "rss_mib": 3800.5}
    delta = track.memory_delta(before, after)
    assert delta == {"pageins_delta": 1000, "pageouts_delta": 10, "decompressions_delta": 1000,
                     "compressions_delta": 2, "swapouts_delta": 0, "swap_delta_mib": 0.02,
                     "swap_fail": True, "rss_delta_mib": None, "footprint_delta_mib": None}
    assert not track.memory_delta(before, {**after, "swap_used_mib": 0.01})["swap_fail"]


BASE_METRICS = '''# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 50
llamacpp:prompt_tokens_cached_total 0
llamacpp:prompt_seconds_total 0.2
llamacpp:tokens_predicted_total 10
llamacpp:tokens_predicted_seconds_total 0.1
llamacpp:spec_decode_num_draft_tokens_total 10
llamacpp:spec_decode_num_accepted_tokens_total 5
llamacpp:spec_decode_num_drafts_total 4
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds 40
llamacpp:prompt_cache_disk_skips_total{reason="lora"} 0
# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 3
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 2
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 0
'''

AFTER_METRICS = '''# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 1074
llamacpp:prompt_tokens_cached_total 0
llamacpp:prompt_seconds_total 1.2
llamacpp:tokens_predicted_total 40
llamacpp:tokens_predicted_seconds_total 1.3e+0
llamacpp:spec_decode_num_draft_tokens_total 34
llamacpp:spec_decode_num_accepted_tokens_total 20
llamacpp:spec_decode_num_drafts_total 14
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 11
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 7
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 2
'''


def test_parse_prometheus_metrics_and_spec_delta():
    before = track.parse_prometheus_metrics(BASE_METRICS)
    after = track.parse_prometheus_metrics(AFTER_METRICS)
    assert before["n_accepted_per_pos"] == {0: 3, 1: 2, 2: 0}
    delta = track.compute_spec_delta(before, after, k=3)
    assert (delta["n_drafts"], delta["n_drafted"], delta["n_accepted"]) == (10, 24, 15)
    assert delta["n_accepted_per_pos"] == {0: 8, 1: 5, 2: 2}
    assert delta["survival"] == {"S_0": 0.8, "S_1": 0.5, "S_2": 0.2, "S_3": 0}
    assert delta["conditional_survival"] == {"S_0": 0.8, "S_1": 0.625, "S_2": 0.4, "S_3": 0}
    assert delta["tau"] == 1.5
    assert delta["acceptance_length_with_target"] == 2.5
    assert delta["acceptance_rate"] == 15 / 24
    assert delta["prefill_tok_s"] == 1024
    assert delta["decode_tok_s"] == pytest.approx(25)
    with pytest.raises(ValueError, match="reset"):
        track.compute_spec_delta(after, before)


def test_position_series_can_be_absent_before_first_draft():
    ar = re.sub(r"^llamacpp:spec_decode_.*$", lambda m: "" if "position=" in m[0] else
                m[0].rsplit(" ", 1)[0] + " 0", BASE_METRICS, flags=re.M)
    ar = track.parse_prometheus_metrics(ar)
    assert ar["n_accepted_per_pos"] == {}
    assert track.compute_spec_delta(ar, ar)["tau"] is None
    assert track.compute_spec_delta(ar, ar)["survival"] == {}
    assert track.compute_spec_delta(ar, track.parse_prometheus_metrics(BASE_METRICS))["survival"]["S_0"] == 3 / 4


def test_missing_required_metric_not_treated_as_zero():
    with pytest.raises(ValueError, match="n_drafts"):
        track.parse_prometheus_metrics(BASE_METRICS.replace("llamacpp:spec_decode_num_drafts_total 4", ""))


def test_check_greedy_parity_exact_match_and_mismatch():
    ref = {"raw_text": "a b\n", "token_ids": [10, 20], "usage": {"completion_tokens": 2},
           "prompt_sha256": "input", "finish_reason": "limit"}
    assert track.check_greedy_parity(ref, ref.copy())["match"]
    different_id = track.check_greedy_parity(ref, {**ref, "token_ids": [10, 21]})
    assert different_id["text_match"] and not different_id["match"]
    assert different_id["first_token_mismatch"] == 1
    different_text = track.check_greedy_parity(ref, {**ref, "raw_text": "a b"})
    assert different_text["token_match"] and not different_text["match"]
    assert different_text["first_text_mismatch"] == 3
    assert not track.check_greedy_parity(ref, {**ref, "prompt_sha256": "different"})["match"]
    incomplete = {**ref, "token_ids": [10]}
    assert not track.check_greedy_parity(incomplete, incomplete)["match"]
    assert track.check_greedy_parity(incomplete, incomplete)["token_match"] is None


def test_prompt_suite_has_two_coding_one_tool_one_reasoning_and_exact_long_lengths():
    suite = track.build_prompt_suite()
    assert len({p.id for p in suite}) == 6
    assert sum(p.id.startswith("python_") for p in suite) == 2
    assert [p.id for p in suite if p.tool] == ["json_tool_call"]
    assert sum(p.id.startswith("algorithm_") for p in suite) == 1
    assert [p.target_tokens for p in suite if p.target_tokens] == [1024, 4096]

    # Simulate the server's real-tokenizer contract, including chat suffix IDs.
    def encode(text):
        pieces = re.findall(r"\w+|[^\w\s]", text)
        return [1, *[sum(map(ord, piece)) + 100 for piece in pieces], 2, 3]

    for prompt in [*suite[-2:], track.Prompt("prefill", "Review these files.", 16384)]:
        ids = track.fit_prompt_tokens(encode, prompt)
        assert len(ids) == prompt.target_tokens
        assert ids[:4] == encode(prompt.text)[:4]
        assert ids[-5:] == encode("```")[-5:]
        assert track.fit_prompt_tokens(encode, prompt) == ids


def test_native_sse_client_captures_final_timing_and_pins_request(monkeypatch):
    class Response:
        status = 200

        def __iter__(self):
            yield b": ping\n"
            for i, part in enumerate([" to=self<|message|>plan",
                                      "<|eom|><|start|>assistant to=user<|message|>OK<|eot|>"]):
                yield b"data: " + json.dumps({"content": part, "tokens": [10 + i], "stop": False}).encode() + b"\n"
            yield b'data: {"stop":true,"stop_type":"limit","tokens_predicted":2,"tokens_evaluated":3,' \
                  b'"timings":{"cache_n":0,"prompt_n":3,"predicted_n":2}}\n'

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("127.0.0.1", 18081, 5)

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/completion")
            assert json.loads(body) == {**track.SAMPLING, "prompt": [1, 2, 3], "n_predict": 2,
                                        "ignore_eos": False, "response_fields": track.FINAL_FIELDS}

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(track.http.client, "HTTPConnection", Connection)
    row = track.stream_completion(18081, [1, 2, 3], 2, 5, require_full_budget=True)
    assert row["token_ids"] == [10, 11]
    assert row["content"] == "OK"
    assert row["reasoning_content"] == "plan"
    assert row["usage"]["completion_tokens"] == 2
    assert row["timings"]["cache_n"] == 0
    assert 0 < row["ttft_s"] <= row["wall_s"]


def test_atem_tool_telemetry_extracts_json_arguments():
    row = track.atem_fields(' to=currency.quote<|message|><atem:function_calls>\n'
                            '<atem:invoke name="currency.quote">\n<atem:parameter name="amount">175</atem:parameter>\n'
                            '<atem:parameter name="base">USD</atem:parameter>\n'
                            '</atem:invoke>\n</atem:function_calls><|eot|>')
    fn = row["tool_calls"][0]["function"]
    assert fn["name"] == "currency.quote"
    assert json.loads(fn["arguments"]) == {"base": "USD", "amount": 175}
