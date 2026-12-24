# C4: Трассировка и восстановление после частичных сбоев

[English](C4-trace.md) · строка C4 плана · Спецификация v1.4: §7.3 (дерево), надёжность раздела 8

Цель: при `trace=True` записывать дерево саммари (уровни, чанки, ссылки «саммари → чанк», usage по уровням) в `SummaryResult.tree`; при `trace=False` дерево остаётся `None`. Упавший чанк повторяется один раз с N=1 и temperature 0.2; повторный сбой всплывает как исключение.

## Зависимости

- B1 (заглушка `SummaryTree` в `result.py` заменяется настоящей структурой), C2/C3 (`process_level`, цикл).
- D1 (далее) сохраняет контракт повторной попытки, когда N кандидатов заменят одного.

## Модель данных (C4-D1, заменяет заглушку B1)

```python
@dataclass(frozen=True)
class ChunkTrace:
    index: int
    text: str
    start: int
    end: int

@dataclass(frozen=True)
class SummaryTrace:
    chunk_index: int
    text: str
    retried: bool = False

@dataclass(frozen=True)
class LevelTrace:
    level: int
    chunks: tuple[ChunkTrace, ...]       # входные чанки уровня, в порядке источника
    summaries: tuple[SummaryTrace, ...]  # выровнены с чанками по позиции
    usage: LevelUsage

@dataclass(frozen=True)
class FinalTrace:
    text: str
    usage: LevelUsage

@dataclass(frozen=True)
class SummaryTree:
    levels: tuple[LevelTrace, ...]  # только map-уровни
    final: FinalTrace
```

`SummaryResult.tree` заполняется только при `trace=True`; иначе — `None`. Ссылки на источник восстанавливаются транзитивно: чанки уровня 0 несут смещения в источник (`chunk.text == source[start:end]`), чанки уровня k+1 — смещения в слитый текст уровня k (C3), а `summary.chunk_index` связывает каждое саммари с его чанком. Суммарный usage восстанавливается: `Σ levels[i].usage + final.usage` равен итогам `result.usage`.

## Поведение

**Трассировка.** Цикл записывает по одному `LevelTrace` на map-уровень (чанки + выровненные саммари с флагом `retried` + `LevelUsage`); финальная свёртка становится `FinalTrace(text, usage)`. Одношаговый путь при `trace=True` даёт дерево с `levels == ()` и только финальной трассой. Проверка `trace` больше нигде не даёт `NotImplementedError`.

**Восстановление.** В `process_level` каждый чанк получает ровно одну попытку восстановления: если `client.complete` падает (после собственных повторов клиента), вызов повторяется один раз с `temperature = 0.2` (N=1), саммари помечается `retried=True`. Второй сбой всплывает — повторный отказ доходит до пользователя как исключение. Упавшие попытки не дают usage; считается только успешный ответ.

## Проверяемые примеры

1. Восстановление: чанк стабильно падает для клиента (его повторы исчерпаны) и проходит на повторной попытке движка с 0.2; перехваченные температуры запросов этого чанка заканчиваются `0.2`; соответствующий `SummaryTrace.retried` истинен; usage уровня считает один успешный ответ.
2. Повторный сбой: чанк падает на обеих температурах → исключение всплывает; суммарное число попыток чанка — повторы клиента + одно восстановление + повторы клиента (третьей попытки движка нет).
3. `trace=True`, иерархия: в `tree.levels` по записи на map-уровень; у уровня 0 `chunk.text == source[start:end]`; `tree.final.text == result.text`; `Σ levels.usage + final.usage` равен `result.usage`.
4. `trace=False`, иерархия: `result.tree is None` (уже проверено сквозным тестом C3; сохраняется).
5. Одношаговый путь с `trace=True`: `tree.levels == ()`, `tree.final.text == result.text`.
6. Флаг восстановления виден в дереве.
7. Ссылки уровня 1: при двух map-уровнях `chunk.text` уровня 1 равен `merged_level0[start:end]` (транзитивные ссылки на источник).

## Приёмка (строка C4 плана)

Восстановить ссылки на источник и суммарный usage из трассы. Всплыть при повторном сбое. Не заполнять дерево при `trace=False`.
