"""B1 tests: SummarizerConfig fields, validation order, JSON round-trip, helpers."""

import json

import pytest

from itersum.config import (
    ClientConfig,
    ScoringConfig,
    SummarizerConfig,
    TokenizerConfig,
    detect_language,
)
from itersum.exceptions import InvalidConfigError
from itersum.infra.tokens import TokenCounter
from itersum.prompts import FOLD_INSTRUCTIONS, POSITION_WORDS, render_prompt


def make_client(**overrides: object) -> ClientConfig:
    values: dict[str, object] = {"model": "gpt-4o-mini"}
    values.update(overrides)
    return ClientConfig(**values)  # type: ignore[arg-type]


def make_config(**overrides: object) -> SummarizerConfig:
    values: dict[str, object] = {"max_input_tokens": 2048, "client": make_client()}
    values.update(overrides)
    return SummarizerConfig(**values)  # type: ignore[arg-type]


def scaffold_tokens(model: str = "gpt-4o-mini", language: str = "en") -> int:
    """Воспроизводит верхнюю оценку скоффолдинга из валидации конфига (I1).

    Системный промпт рендерится с инструкцией прохода (leaf и final) и пустым
    вопросом; позиционное слово — самое длинное; разряды part/total — 9999.
    """
    counter = TokenCounter(model_name=model)
    longest_position = max(POSITION_WORDS[language], key=len)
    scaffolds: list[int] = []
    for instruction in (
        FOLD_INSTRUCTIONS[language]["leaf"],
        FOLD_INSTRUCTIONS[language]["final"],
    ):
        system = counter.count(
            render_prompt("system", language, instruction=instruction, question="")
        )
        leaf = counter.count(
            render_prompt(
                "leaf",
                language,
                part="9999",
                total="9999",
                position=longest_position,
                text="",
                question="",
            )
        )
        final = counter.count(
            render_prompt(
                "final",
                language,
                part="9999",
                total="9999",
                position=longest_position,
                text="",
                question="",
            )
        )
        scaffolds.append(system + max(leaf, final))
    return max(scaffolds)


class TestFieldValidation:
    def test_max_input_tokens_below_1024_raises(self) -> None:
        with pytest.raises(InvalidConfigError, match="max_input_tokens"):
            make_config(max_input_tokens=1023)

    def test_max_input_tokens_1024_ok(self) -> None:
        # 1024 - 512 completion - scaffolding must still leave usable >= 512,
        # so this needs the smallest legal completion reserve.
        assert make_config(max_input_tokens=1024, max_completion_tokens=64) is not None

    def test_max_completion_tokens_range(self) -> None:
        with pytest.raises(InvalidConfigError, match="max_completion_tokens"):
            make_config(max_completion_tokens=63)
        with pytest.raises(InvalidConfigError, match="max_completion_tokens"):
            make_config(max_completion_tokens=8193)

    def test_question_default_and_round_trip(self) -> None:
        # B2-D3: question — единый механизм пользовательского дополнения;
        # пусто по умолчанию.
        assert make_config().question == ""
        cfg = make_config(question="Сосредоточьтесь на датах и числах.")
        restored = SummarizerConfig.from_json(json.loads(json.dumps(cfg.to_json())))
        assert restored.question == "Сосредоточьтесь на датах и числах."

    def test_reasoning_effort_values(self) -> None:
        cfg = make_config(
            client=ClientConfig(model="m", base_url="http://x/v1", reasoning_effort="low")
        )
        assert cfg.client.reasoning_effort == "low"
        make_config(client=ClientConfig(model="m", base_url="http://x/v1", reasoning_effort="high"))
        with pytest.raises(InvalidConfigError, match="reasoning_effort"):
            make_config(
                client=ClientConfig(model="m", base_url="http://x/v1", reasoning_effort="medium")
            )

    def test_overlap_ratio_boundaries(self) -> None:
        make_config(overlap_ratio=0.25)
        with pytest.raises(InvalidConfigError, match="overlap_ratio"):
            make_config(overlap_ratio=0.26)

    def test_max_depth_range(self) -> None:
        with pytest.raises(InvalidConfigError, match="max_depth"):
            make_config(max_depth=0)
        with pytest.raises(InvalidConfigError, match="max_depth"):
            make_config(max_depth=33)

    def test_n_candidates_range(self) -> None:
        with pytest.raises(InvalidConfigError, match="n_candidates"):
            make_config(n_candidates=0)
        make_config(n_candidates=8)
        with pytest.raises(InvalidConfigError, match="n_candidates_final"):
            make_config(n_candidates_final=9)

    def test_sampling_temperatures_rejects_empty_and_lists(self) -> None:
        with pytest.raises(InvalidConfigError, match="sampling_temperatures"):
            make_config(sampling_temperatures=())
        with pytest.raises(InvalidConfigError, match="sampling_temperatures"):
            make_config(sampling_temperatures=[0.3, 0.7])

    def test_language_values(self) -> None:
        for language in ("ru", "en", "auto"):
            make_config(language=language)
        with pytest.raises(InvalidConfigError, match="language"):
            make_config(language="zz")

    def test_prompt_lang_values(self) -> None:
        for prompt_lang in ("ru", "en", None):
            make_config(prompt_lang=prompt_lang)
        with pytest.raises(InvalidConfigError, match="prompt_lang"):
            make_config(prompt_lang="auto")

    def test_grammar_model_ru_rejects_agentlans(self) -> None:
        with pytest.raises(InvalidConfigError, match="grammar_model_ru"):
            make_config(grammar_model_ru="agentlans/anything")
        make_config(grammar_model_ru="s-nlp/ruRoberta-large-RuCoLa-v1")

    def test_weights_must_sum_to_one(self) -> None:
        with pytest.raises(InvalidConfigError, match="weights"):
            make_config(weights=(0.6, 0.5))
        make_config(weights=(0.5, 0.5))

    def test_min_compression_ratio_range(self) -> None:
        with pytest.raises(InvalidConfigError, match="min_compression_ratio"):
            make_config(min_compression_ratio=0.0)
        with pytest.raises(InvalidConfigError, match="min_compression_ratio"):
            make_config(min_compression_ratio=1.01)

    def test_bool_is_not_int(self) -> None:
        with pytest.raises(InvalidConfigError, match="max_input_tokens"):
            make_config(max_input_tokens=True)

    def test_extra_prompts_malformed_raises(self) -> None:
        with pytest.raises(InvalidConfigError, match="extra_prompts"):
            make_config(extra_prompts={"zzz": "{text}"})

    def test_type_errors_are_reported(self) -> None:
        with pytest.raises(InvalidConfigError, match="language"):
            make_config(language=42)
        with pytest.raises(InvalidConfigError, match="overlap_ratio"):
            make_config(overlap_ratio="0.1")
        with pytest.raises(InvalidConfigError, match="grammar_model_en"):
            make_config(grammar_model_en=123)

    def test_weights_bad_shape_raises(self) -> None:
        with pytest.raises(InvalidConfigError, match="weights"):
            make_config(weights=(0.5,))


class TestUsableBoundary:
    def test_usable_511_raises_512_and_513_ok(self) -> None:
        scaffold = scaffold_tokens()
        completion = 1000
        with pytest.raises(InvalidConfigError, match="usable"):
            make_config(
                max_input_tokens=completion + scaffold + 511,
                max_completion_tokens=completion,
                language="en",
            )
        make_config(
            max_input_tokens=completion + scaffold + 512,
            max_completion_tokens=completion,
            language="en",
        )
        make_config(
            max_input_tokens=completion + scaffold + 513,
            max_completion_tokens=completion,
            language="en",
        )

    def test_usable_auto_language_takes_the_minimum(self) -> None:
        # With language="auto" the scaffold is counted for both RU and EN and the
        # minimum usable wins, so the RU (longer) templates decide the boundary.
        scaffold = scaffold_tokens(language="ru")
        completion = 1000
        with pytest.raises(InvalidConfigError, match="usable"):
            make_config(
                max_input_tokens=completion + scaffold + 511,
                max_completion_tokens=completion,
                language="auto",
            )
        make_config(
            max_input_tokens=completion + scaffold + 512,
            max_completion_tokens=completion,
            language="auto",
        )

    def test_from_json_defaults_tokenizer_name_to_none(self) -> None:
        # Мутант None->True у get("tokenizer.name", None) меняет дефолт для
        # JSON без ключа tokenizer.name; тест фиксирует None.
        data = {"max_input_tokens": 2048, "client.model": "gpt-4o-mini"}
        cfg = SummarizerConfig.from_json(data)
        assert cfg.tokenizer.name is None

    def test_prompt_lang_selects_the_language_scaffold(self) -> None:
        # Мутант If->If_False в payload_usable прячет ветку prompt_lang.
        # Различающий случай: prompt_lang переопределяет язык конфига.
        ru_usable = make_config(language="ru").payload_usable()
        en_usable = make_config(language="en").payload_usable()
        assert make_config(prompt_lang="ru").payload_usable() == ru_usable
        assert make_config(language="ru", prompt_lang="en").payload_usable() == en_usable
        assert make_config(language="en", prompt_lang="ru").payload_usable() == ru_usable
        assert ru_usable <= en_usable

    def test_small_max_input_with_large_completion_raises_usable(self) -> None:
        with pytest.raises(InvalidConfigError, match="usable"):
            make_config(max_input_tokens=1024, max_completion_tokens=4096)

    def test_payload_usable_question_override(self) -> None:
        # E5-D6: вопрос из вызова обязан входить в бюджет полезной нагрузки;
        # вопрос из конфигурации остаётся запасным при пустом вопросе вызова.
        config = make_config()
        counter = TokenCounter(model_name="gpt-4o-mini")
        base = config.payload_usable(counter)
        long_question = "Вопрос? " * 200
        with_question = config.payload_usable(counter, question=long_question)
        assert with_question < base
        assert config.payload_usable(counter, question="") == base
        configured = make_config(question="Короткий вопрос? " * 5)
        assert configured.payload_usable(counter) < base
        assert configured.payload_usable(counter, question="") == configured.payload_usable(counter)
        assert configured.payload_usable(
            counter, question=long_question
        ) < configured.payload_usable(counter)


class TestNestedConfigs:
    def test_client_model_is_required(self) -> None:
        with pytest.raises(InvalidConfigError, match="client.model"):
            ClientConfig()

    def test_client_rate_limits(self) -> None:
        with pytest.raises(InvalidConfigError, match="rate_max_simultaneous"):
            make_client(rate_max_simultaneous=0)
        with pytest.raises(InvalidConfigError, match="rate_max_per_minute"):
            make_client(rate_max_per_minute=0)
        with pytest.raises(InvalidConfigError, match="rate_min_delay"):
            make_client(rate_min_delay=-1.0)
        with pytest.raises(InvalidConfigError, match="retry_times_sec"):
            make_client(retry_times_sec=(0.1, "x"))

    def test_tokenizer_backend_values(self) -> None:
        with pytest.raises(InvalidConfigError, match="tokenizer.backend"):
            TokenizerConfig(backend="bogus")
        with pytest.raises(InvalidConfigError, match="tokenizer.name"):
            TokenizerConfig(name="")

    def test_scoring_backend_values(self) -> None:
        with pytest.raises(InvalidConfigError, match="scoring.backend"):
            ScoringConfig(backend="bogus")

    def test_client_reads_env_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
        client = ClientConfig(model="gpt-4o-mini")
        assert client.api_key == "env-key"
        assert client.base_url == "http://localhost:8000/v1"


class TestJsonRoundTrip:
    def full_config(self, monkeypatch: pytest.MonkeyPatch) -> SummarizerConfig:
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
        return SummarizerConfig(
            max_input_tokens=4096,
            max_completion_tokens=512,
            overlap_ratio=0.15,
            max_depth=6,
            n_candidates=3,
            n_candidates_final=5,
            sampling_temperatures=(0.2, 0.6, 1.0),
            language="ru",
            grammar_model_en="agentlans/snowflake-arctic-xs-grammar-classifier",
            grammar_model_ru="s-nlp/ruRoberta-large-RuCoLa-v1",
            readability_model_en="agentlans/deberta-v3-base-readability-v2",
            weights=(0.6, 0.4),
            min_compression_ratio=0.9,
            prompt_lang="ru",
            scoring=ScoringConfig(backend="spacy", spacy_package="itersum_scorers"),
            client=ClientConfig(
                base_url="http://localhost:8000/v1",
                model="gpt-4o-mini",
                rate_min_delay=1.0,
                rate_max_simultaneous=5,
                rate_max_per_minute=50,
                retry_times_sec=(1, 2, 3),
                cache_dir="/tmp/itersum-cache",
            ),
            tokenizer=TokenizerConfig(backend="tiktoken", name=None),
            trace=False,
            extra_prompts={"leaf": "Custom {text} {part}"},
        )

    def test_round_trip_equality(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = self.full_config(monkeypatch)
        data = cfg.to_json()
        assert "client.api_key" not in data
        assert SummarizerConfig.from_json(data) == cfg

    def test_round_trip_excludes_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cfg = make_config(client=make_client(api_key="secret-key-123"))
        assert "client.api_key" not in cfg.to_json()
        assert "secret-key-123" not in repr(cfg)
        assert "<redacted>" in repr(cfg.client)

    def test_from_json_unknown_key_raises(self) -> None:
        data = make_config().to_json()
        data["bogus.key"] = 1
        with pytest.raises(InvalidConfigError, match="bogus.key"):
            SummarizerConfig.from_json(data)

    def test_from_json_missing_required_key_raises(self) -> None:
        data = make_config().to_json()
        del data["max_input_tokens"]
        with pytest.raises(InvalidConfigError, match="max_input_tokens"):
            SummarizerConfig.from_json(data)

    def test_from_json_missing_client_model_raises(self) -> None:
        data = make_config().to_json()
        del data["client.model"]
        with pytest.raises(InvalidConfigError, match="client.model"):
            SummarizerConfig.from_json(data)


class TestConfigHelpers:
    def test_temperatures_cycle(self) -> None:
        cfg = make_config(sampling_temperatures=(0.2,))
        assert cfg.temperatures_for(3) == (0.2, 0.2, 0.2)
        default = make_config()
        assert default.temperatures_for(3) == (0.3, 0.7, 1.0)
        assert default.temperatures_for(5) == (0.3, 0.7, 1.0, 0.3, 0.7)

    def test_resolve_prompt_lang(self) -> None:
        assert make_config(language="en").resolve_prompt_lang("любой текст") == "en"
        assert make_config(language="auto").resolve_prompt_lang("русский текст") == "ru"
        assert (
            make_config(language="auto", prompt_lang="en").resolve_prompt_lang("русский текст")
            == "en"
        )

    def test_detect_language_boundaries(self) -> None:
        assert detect_language("а" * 30 + "a" * 70) == "ru"
        assert detect_language("а" * 29 + "a" * 71) == "en"
        assert detect_language("12345 !!!") == "en"

    def test_config_is_frozen(self) -> None:
        cfg = make_config()
        with pytest.raises(AttributeError):
            cfg.max_depth = 5  # type: ignore[misc]
