Mutatest diagnostic summary
===========================
 - Source location: /home/bond005/sources/github/itersum/src/itersum/evaluation/h10
 - Test commands: ['/tmp/opencode/mutest2-venv/bin/python', '-m', 'pytest', '-q', 'tests/evaluation/h10', '-m', 'not model']
 - Mode: s
 - Excluded files: []
 - N locations input: 25
 - Random seed: 20270101

Random sample details
---------------------
 - Total locations mutated: 25
 - Total locations identified: 3127
 - Location sample coverage: 0.80 %


Running time details
--------------------
 - Clean trial 1 run time: 0:00:07.146714
 - Clean trial 2 run time: 0:00:04.455911
 - Mutation trials total run time: 0:03:51.416127

Overall mutation trial summary
==============================
 - SURVIVED: 10
 - DETECTED: 41
 - TOTAL RUNS: 51
 - RUN DATETIME: 2027-01-01 15:09:13.276694+00:00


Mutations by result status
==========================


SURVIVED
--------
 - src/itersum/evaluation/h10/live.py: (l: 154, c: 17) - mutation from <class 'ast.BitOr'> to <class 'ast.BitAnd'>
 - src/itersum/evaluation/h10/live.py: (l: 238, c: 60) - mutation from None to False
 - src/itersum/evaluation/h10/run.py: (l: 120, c: 47) - mutation from None to False
 - src/itersum/evaluation/h10/run.py: (l: 246, c: 22) - mutation from <class 'ast.BitOr'> to <class 'ast.BitXor'>
 - src/itersum/evaluation/h10/stages.py: (l: 1793, c: 76) - mutation from <class 'ast.LtE'> to <class 'ast.NotEq'>
 - src/itersum/evaluation/h10/stages.py: (l: 1996, c: 15) - mutation from <class 'ast.NotEq'> to <class 'ast.Lt'>
 - src/itersum/evaluation/h10/stages.py: (l: 2053, c: 64) - mutation from False to True
 - src/itersum/evaluation/h10/stages_final.py: (l: 279, c: 28) - mutation from <class 'ast.GtE'> to <class 'ast.Gt'>
 - src/itersum/evaluation/h10/stages_final.py: (l: 1151, c: 22) - mutation from None to True
 - src/itersum/evaluation/h10/trial.py: (l: 95, c: 36) - mutation from <class 'ast.Eq'> to <class 'ast.GtE'>


DETECTED
--------
 - src/itersum/evaluation/h10/accuracy.py: (l: 93, c: 23) - mutation from <class 'ast.Sub'> to <class 'ast.Add'>
 - src/itersum/evaluation/h10/accuracy.py: (l: 93, c: 23) - mutation from <class 'ast.Sub'> to <class 'ast.Div'>
 - src/itersum/evaluation/h10/accuracy.py: (l: 93, c: 23) - mutation from <class 'ast.Sub'> to <class 'ast.Pow'>
 - src/itersum/evaluation/h10/accuracy.py: (l: 93, c: 23) - mutation from <class 'ast.Sub'> to <class 'ast.FloorDiv'>
 - src/itersum/evaluation/h10/accuracy.py: (l: 93, c: 23) - mutation from <class 'ast.Sub'> to <class 'ast.Mult'>
 - src/itersum/evaluation/h10/accuracy.py: (l: 93, c: 23) - mutation from <class 'ast.Sub'> to <class 'ast.Mod'>
 - src/itersum/evaluation/h10/matching.py: (l: 125, c: 4) - mutation from If_Statement to If_True
 - src/itersum/evaluation/h10/matching.py: (l: 125, c: 4) - mutation from If_Statement to If_False
 - src/itersum/evaluation/h10/pipeline.py: (l: 85, c: 47) - mutation from <class 'ast.IsNot'> to <class 'ast.Is'>
 - src/itersum/evaluation/h10/register.py: (l: 132, c: 8) - mutation from If_Statement to If_False
 - src/itersum/evaluation/h10/register.py: (l: 132, c: 8) - mutation from If_Statement to If_True
 - src/itersum/evaluation/h10/register.py: (l: 135, c: 44) - mutation from <class 'ast.NotEq'> to <class 'ast.Gt'>
 - src/itersum/evaluation/h10/register.py: (l: 135, c: 44) - mutation from <class 'ast.NotEq'> to <class 'ast.LtE'>
 - src/itersum/evaluation/h10/register.py: (l: 135, c: 44) - mutation from <class 'ast.NotEq'> to <class 'ast.Lt'>
 - src/itersum/evaluation/h10/register.py: (l: 135, c: 44) - mutation from <class 'ast.NotEq'> to <class 'ast.GtE'>
 - src/itersum/evaluation/h10/register.py: (l: 135, c: 44) - mutation from <class 'ast.NotEq'> to <class 'ast.Eq'>
 - src/itersum/evaluation/h10/run.py: (l: 89, c: 25) - mutation from <class 'ast.Add'> to <class 'ast.Div'>
 - src/itersum/evaluation/h10/run.py: (l: 89, c: 25) - mutation from <class 'ast.Add'> to <class 'ast.Pow'>
 - src/itersum/evaluation/h10/run.py: (l: 89, c: 25) - mutation from <class 'ast.Add'> to <class 'ast.Sub'>
 - src/itersum/evaluation/h10/run.py: (l: 89, c: 25) - mutation from <class 'ast.Add'> to <class 'ast.Mult'>
 - src/itersum/evaluation/h10/run.py: (l: 89, c: 25) - mutation from <class 'ast.Add'> to <class 'ast.FloorDiv'>
 - src/itersum/evaluation/h10/run.py: (l: 89, c: 25) - mutation from <class 'ast.Add'> to <class 'ast.Mod'>
 - src/itersum/evaluation/h10/selection.py: (l: 238, c: 15) - mutation from None to False
 - src/itersum/evaluation/h10/selection.py: (l: 238, c: 15) - mutation from None to True
 - src/itersum/evaluation/h10/stages.py: (l: 338, c: 16) - mutation from If_Statement to If_False
 - src/itersum/evaluation/h10/stages.py: (l: 338, c: 16) - mutation from If_Statement to If_True
 - src/itersum/evaluation/h10/stages.py: (l: 1672, c: 16) - mutation from If_Statement to If_True
 - src/itersum/evaluation/h10/stages.py: (l: 1672, c: 16) - mutation from If_Statement to If_False
 - src/itersum/evaluation/h10/stages.py: (l: 1996, c: 15) - mutation from <class 'ast.NotEq'> to <class 'ast.LtE'>
 - src/itersum/evaluation/h10/stages.py: (l: 1996, c: 15) - mutation from <class 'ast.NotEq'> to <class 'ast.Gt'>
 - src/itersum/evaluation/h10/stages.py: (l: 1996, c: 15) - mutation from <class 'ast.NotEq'> to <class 'ast.Eq'>
 - src/itersum/evaluation/h10/stages.py: (l: 1996, c: 15) - mutation from <class 'ast.NotEq'> to <class 'ast.GtE'>
 - src/itersum/evaluation/h10/stages.py: (l: 2103, c: 11) - mutation from <class 'ast.Is'> to <class 'ast.IsNot'>
 - src/itersum/evaluation/h10/stages_final.py: (l: 244, c: 16) - mutation from If_Statement to If_False
 - src/itersum/evaluation/h10/stages_final.py: (l: 244, c: 16) - mutation from If_Statement to If_True
 - src/itersum/evaluation/h10/stages_final.py: (l: 997, c: 15) - mutation from <class 'ast.Or'> to <class 'ast.And'>
 - src/itersum/evaluation/h10/stages_release.py: (l: 423, c: 4) - mutation from If_Statement to If_True
 - src/itersum/evaluation/h10/stages_release.py: (l: 423, c: 4) - mutation from If_Statement to If_False
 - src/itersum/evaluation/h10/stages_release.py: (l: 555, c: 32) - mutation from <class 'ast.Is'> to <class 'ast.IsNot'>
 - src/itersum/evaluation/h10/trial.py: (l: 95, c: 36) - mutation from <class 'ast.Eq'> to <class 'ast.NotEq'>
 - src/itersum/evaluation/h10/trial.py: (l: 108, c: 11) - mutation from <class 'ast.Or'> to <class 'ast.And'>