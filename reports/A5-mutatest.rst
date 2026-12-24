Mutatest diagnostic summary
===========================
 - Source location: /home/bond005/sources/github/itersum/src/itersum
 - Test commands: ['/tmp/opencode/mutest2-venv/bin/python', '-m', 'pytest', '-q']
 - Mode: s
 - Excluded files: []
 - N locations input: 25
 - Random seed: 20261223

Random sample details
---------------------
 - Total locations mutated: 25
 - Total locations identified: 353
 - Location sample coverage: 7.08 %


Running time details
--------------------
 - Clean trial 1 run time: 0:00:03.195346
 - Clean trial 2 run time: 0:00:03.166174
 - Mutation trials total run time: 0:02:12.503397

Overall mutation trial summary
==============================
 - SURVIVED: 11
 - DETECTED: 28
 - ERROR: 2
 - TOTAL RUNS: 41
 - RUN DATETIME: 2026-12-23 16:23:24.541036+00:00


Mutations by result status
==========================


SURVIVED
--------
 - src/itersum/config.py: (l: 37, c: 13) - mutation from <class 'ast.BitOr'> to <class 'ast.BitAnd'>
 - src/itersum/config.py: (l: 39, c: 30) - mutation from False to None
 - src/itersum/config.py: (l: 50, c: 68) - mutation from None to True
 - src/itersum/config.py: (l: 74, c: 11) - mutation from <class 'ast.Eq'> to <class 'ast.LtE'>
 - src/itersum/result.py: (l: 8, c: 0) - mutation from If_Statement to If_True
 - src/itersum/infra/storage.py: (l: 110, c: 27) - mutation from <class 'ast.BitOr'> to <class 'ast.BitXor'>
 - src/itersum/infra/storage.py: (l: 110, c: 42) - mutation from <class 'ast.BitOr'> to <class 'ast.BitAnd'>
 - src/itersum/infra/storage.py: (l: 110, c: 62) - mutation from None to False
 - src/itersum/core/summarizer.py: (l: 23, c: 77) - mutation from None to True
 - src/itersum/infra/tokens.py: (l: 122, c: 23) - mutation from <class 'ast.BitOr'> to <class 'ast.BitXor'>
 - src/itersum/infra/tokens.py: (l: 123, c: 32) - mutation from <class 'ast.BitOr'> to <class 'ast.BitXor'>


DETECTED
--------
 - src/itersum/prompts/__init__.py: (l: 79, c: 4) - mutation from If_Statement to If_False
 - src/itersum/prompts/__init__.py: (l: 79, c: 4) - mutation from If_Statement to If_True
 - src/itersum/prompts/__init__.py: (l: 81, c: 15) - mutation from <class 'ast.Or'> to <class 'ast.And'>
 - src/itersum/prompts/__init__.py: (l: 96, c: 11) - mutation from <class 'ast.NotIn'> to <class 'ast.In'>
 - src/itersum/infra/client.py: (l: 65, c: 41) - mutation from <class 'ast.Eq'> to <class 'ast.GtE'>
 - src/itersum/infra/client.py: (l: 65, c: 41) - mutation from <class 'ast.Eq'> to <class 'ast.Lt'>
 - src/itersum/infra/client.py: (l: 65, c: 41) - mutation from <class 'ast.Eq'> to <class 'ast.Gt'>
 - src/itersum/infra/client.py: (l: 65, c: 41) - mutation from <class 'ast.Eq'> to <class 'ast.LtE'>
 - src/itersum/infra/client.py: (l: 65, c: 41) - mutation from <class 'ast.Eq'> to <class 'ast.NotEq'>
 - src/itersum/config.py: (l: 41, c: 7) - mutation from <class 'ast.Or'> to <class 'ast.And'>
 - src/itersum/config.py: (l: 54, c: 8) - mutation from If_Statement to If_True
 - src/itersum/config.py: (l: 54, c: 8) - mutation from If_Statement to If_False
 - src/itersum/config.py: (l: 74, c: 11) - mutation from <class 'ast.Eq'> to <class 'ast.GtE'>
 - src/itersum/config.py: (l: 74, c: 11) - mutation from <class 'ast.Eq'> to <class 'ast.NotEq'>
 - src/itersum/config.py: (l: 74, c: 11) - mutation from <class 'ast.Eq'> to <class 'ast.Gt'>
 - src/itersum/config.py: (l: 74, c: 11) - mutation from <class 'ast.Eq'> to <class 'ast.Lt'>
 - src/itersum/config.py: (l: 76, c: 8) - mutation from If_Statement to If_False
 - src/itersum/config.py: (l: 76, c: 8) - mutation from If_Statement to If_True
 - src/itersum/config.py: (l: 165, c: 8) - mutation from If_Statement to If_False
 - src/itersum/config.py: (l: 165, c: 8) - mutation from If_Statement to If_True
 - src/itersum/infra/storage.py: (l: 86, c: 8) - mutation from If_Statement to If_False
 - src/itersum/infra/storage.py: (l: 86, c: 8) - mutation from If_Statement to If_True
 - src/itersum/infra/storage.py: (l: 100, c: 51) - mutation from True to None
 - src/itersum/infra/storage.py: (l: 100, c: 51) - mutation from True to False
 - src/itersum/core/summarizer.py: (l: 70, c: 8) - mutation from If_Statement to If_True
 - src/itersum/core/summarizer.py: (l: 70, c: 8) - mutation from If_Statement to If_False
 - src/itersum/infra/tokens.py: (l: 122, c: 53) - mutation from None to True
 - src/itersum/infra/tokens.py: (l: 122, c: 53) - mutation from None to False


ERROR
-----
 - src/itersum/config.py: (l: 96, c: 18) - mutation from True to False
 - src/itersum/infra/tokens.py: (l: 28, c: 12) - mutation from <class 'ast.Div'> to <class 'ast.Add'>