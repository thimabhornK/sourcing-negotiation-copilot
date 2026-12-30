import pandas as pd
import pytest

from copilot.agents.llm import OfflineLLM
from copilot.cloud import bigquery as bq
from copilot.eval import live

QUERIES = ["vendor_score", "top_vendors_by_spend", "most_expensive_vendors", "late_vendors",
           "spend_by_category"]


@pytest.mark.parametrize("name", QUERIES)
def test_bigquery_sql_is_valid_syntax(name):
    sqlglot = pytest.importorskip("sqlglot")
    sql = bq.render_sql(name, "my-project.sourcing_copilot", limit=7)
    assert "{" not in sql and "my-project.sourcing_copilot.po_scored" in sql
    sqlglot.parse_one(sql, read="bigquery")


def test_limit_is_always_an_integer():
    assert "LIMIT 7" in bq.render_sql("late_vendors", "p.d", limit="7")
    with pytest.raises(ValueError):
        bq.render_sql("late_vendors", "p.d", limit="7; DROP TABLE x")


def test_null_parameters_get_a_declared_type():
    pytest.importorskip("google.cloud.bigquery")
    params = {p.name: (p.type_, p.value) for p in bq.query_parameters(
        {"year": None, "category": "steel_sheet", "n": 5, "w_price": 0.25})}
    assert params == {"year": ("INT64", None), "category": ("STRING", "steel_sheet"),
                      "w_price": ("FLOAT64", 0.25)}


def test_compare_accepts_rounding_noise_and_rejects_real_differences():
    local = pd.DataFrame({"vendor_id": ["V-1", "V-2"], "spend_usd": [9_182_934.0, 100.0],
                          "score": [80.1, 70.0]})
    assert bq.compare(local, local.assign(score=[80.2, 70.0]))["match"]
    assert not bq.compare(local, local.assign(score=[81.5, 70.0]))["match"]
    assert not bq.compare(local, local.assign(vendor_id=["V-2", "V-1"]))["match"]
    assert not bq.compare(local, local.head(1))["match"]


@pytest.mark.parametrize("column,value,noise,real", [
    ("on_time_rate", 0.90, 0.901, 0.80), ("late_pct", 12.0, 12.1, 12.3),
    ("spend_usd", 500.0, 501.0, 503.0), ("po_lines", 40, 40, 41)])
def test_compare_judges_each_column_by_its_own_rounding(column, value, noise, real):
    local = pd.DataFrame({"vendor_id": ["V-1"], column: [value], "big_usd": [9e8]})
    assert bq.compare(local, local.assign(**{column: noise}))["match"]
    result = bq.compare(local, local.assign(**{column: real}))
    assert not result["match"] and result["columns_that_differ"] == [column]
    assert not bq.compare(local, local.assign(**{column: float("nan")}))["match"]


def test_every_bigquery_query_has_a_local_counterpart(trained):
    names = {name for name, _, _ in bq.parity_cases()}
    assert names == set(QUERIES)
    for _, _, local_fn in bq.parity_cases():
        assert len(local_fn()) > 0


class CountsTokens(OfflineLLM):
    name = "fake-model"

    def write(self, question, draft, facts, span, feedback=""):
        span.update(tokens_in=120, tokens_out=40, cost_usd=0.0002)
        return draft


def test_live_evaluation_harness_runs_with_any_model(trained):
    report = live.run(CountsTokens(), pause=0, limit=6)
    answers = report["answers"]
    assert report["model"] == "fake-model" and report["routing"]["cases"] == 6
    assert answers["turns"] == 6 and answers["passed_number_review_first_time"] == 1.0
    assert answers["tokens_per_turn"] == {"in": 120, "out": 40}
    assert answers["cost_per_1000_turns_usd"] == 0.2


def test_model_errors_are_described_without_the_key():
    from copilot.agents.llm import describe_error

    text = describe_error(ValueError("400 API key not valid: AIzaSyA1234567890abcdefghijklmn"))
    assert text.startswith("ValueError: 400 API key not valid") and "AIza" not in text


def test_live_evaluation_stops_when_the_model_cannot_be_reached():
    class Broken(CountsTokens):
        def _generate(self, system, user, span, as_json=False):
            raise PermissionError("403 PERMISSION_DENIED")

    with pytest.raises(SystemExit, match="403 PERMISSION_DENIED"):
        live.run(Broken(), pause=0, limit=1)
