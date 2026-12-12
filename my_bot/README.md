# Team name: <Sastha Stockfish>

**Members:** <B.Avanith (25B1013)>, <Aryan Balabadrula (25B1098)>

## Our approach
<!-- 5 to 10 lines: how your bot evaluates positions, how it searches, how it manages time. -->
Search: negamax with alpha-beta pruning, Principal Variation Search and iterative deepening.
Search speed-ups: transposition table, null-move pruning, reverse futility pruning, late move reductions and a check extension.
Move ordering: TT move, MVV-LVA captures, killer moves and the history heuristic.
Quiescence search: captures only (all moves when in check), with stand-pat, delta pruning and skipping of losing captures.
Evaluation: material plus piece-square tables, blended between middlegame and endgame by game phase.
Pawns and pieces: passed, isolated and doubled pawn terms (cached), piece mobility, rook open-file and seventh-rank bonuses, and a bishop-pair bonus.
King and endgame: king safety (pawn shield, open files, enemy pieces in the king zone) and a mop-up bonus for converting won endgames.
Time management: a deadline of 85% of the time limit with a safety reserve, and the best move from the last completed depth is always kept.

## AI tools used
<!-- Which tools you used (if any) and for what. -->
Claude: To help understand the algorithms and in writing the code.
ChatGPT: To look up python-chess/python syntax.