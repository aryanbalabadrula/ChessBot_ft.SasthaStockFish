"""
Chessbot League: your bot.

The arena imports this file and calls get_move() every time it is your turn.
Right now it plays a random legal move. Make it smarter!

Rules of the interface:
  * get_move(board, time_limit) must return a chess.Move from board.legal_moves.
  * You have `time_limit` seconds (0.25 s in Round 1, 0.5 s in Round 2, 1 s in the finals).
    Going over loses the game.
  * Submit ONE file, bot.py (at most 100 KB), using python-chess, numpy and the
    standard library. Only bot.py is used: no helper modules or data files.
    Memory: 256 MB, so keep big caches (transposition tables) bounded.
  * Global variables survive between moves of the same game, not between games.
  * Use python-chess for the rules (board.legal_moves, board.push(), board.pop(),
    board.is_game_over() ...). Never hard-code the rules of chess: later rounds
    may change them.

Docs: https://python-chess.readthedocs.io
"""

import random
import time

import chess

# =============================================================================
# SECTION 0: SHARED CONSTANTS
# Both of you use these (evaluation for scoring, search for MVV-LVA ordering).
# Change them only after agreeing with each other.
# =============================================================================

#PIECE_VALUES = {
#   chess.PAWN: 100,
#     chess.KNIGHT: 320,
#    chess.BISHOP: 330,
#    chess.ROOK: 500,
#    chess.QUEEN: 900,
#    chess.KING: 0,
#}

MATE_SCORE = 100000000000000000000000000000000000000

# =============================================================================
# SECTION 1: EVALUATION  (owner: you)
#
# CONTRACT with search:
#   evaluate(board) -> int
#   * Centipawns (pawn = 100).
#   * ALWAYS FROM WHITE'S POINT OF VIEW, whoever is to move:
#       positive = good for White, negative = good for Black.
#       (+200 means White is up two pawns, even when it is Black's turn.)
#   * Search handles checkmate and stalemate, so evaluate() never has to.
#   * Must return a plain int, and be as fast as possible.
#
# Evaluate never looks at board.turn. If search is negamax, SEARCH must flip
# the sign at every leaf and in quiescence stand-pat:
#       score = evaluate(board) if board.turn == chess.WHITE else -evaluate(board)
#
# Put your constants and tables (PSTs, bonuses, masks) in this section,
# built once at import time, not inside evaluate().
# =============================================================================

# --- Your constants and tables go here -------------------------------------

# --- Constants --------------------------------------------------------------
# Indexed by piece_type - 1: Pawn, Knight, Bishop, Rook, Queen, King
MG_VALUE = [82, 337, 365, 477, 1025, 0]
EG_VALUE = [94, 281, 297, 512, 936, 0]

# Indexed by piece_type directly (index 0 unused). Max phase = 24.
PHASE_WEIGHT = [0, 0, 1, 1, 2, 4, 0]

# PeSTO tables, written a8..h1 (row 1 = rank 8).
MG_PST = [
    [  # pawn
          0,   0,   0,   0,   0,   0,  0,   0,
         98, 134,  61,  95,  68, 126, 34, -11,
         -6,   7,  26,  31,  65,  56, 25, -20,
        -14,  13,   6,  21,  23,  12, 17, -23,
        -27,  -2,  -5,  12,  17,   6, 10, -25,
        -26,  -4,  -4, -10,   3,   3, 33, -12,
        -35,  -1, -20, -23, -15,  24, 38, -22,
          0,   0,   0,   0,   0,   0,  0,   0],
    [  # knight
        -167, -89, -34, -49,  61, -97, -15, -107,
         -73, -41,  72,  36,  23,  62,   7,  -17,
         -47,  60,  37,  65,  84, 129,  73,   44,
          -9,  17,  19,  53,  37,  69,  18,   22,
         -13,   4,  16,  13,  28,  19,  21,   -8,
         -23,  -9,  12,  10,  19,  17,  25,  -16,
         -29, -53, -12,  -3,  -1,  18, -14,  -19,
        -105, -21, -58, -33, -17, -28, -19,  -23],
    [  # bishop
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21],
    [  # rook
         32,  42,  32,  51, 63,  9,  31,  43,
         27,  32,  58,  62, 80, 67,  26,  44,
         -5,  19,  26,  36, 17, 45,  61,  16,
        -24, -11,   7,  26, 24, 35,  -8, -20,
        -36, -26, -12,  -1,  9, -7,   6, -23,
        -45, -25, -16, -17,  3,  0,  -5, -33,
        -44, -16, -20,  -9, -1, 11,  -6, -71,
        -19, -13,   1,  17, 16,  7, -37, -26],
    [  # queen
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50],
    [  # king
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14],
]

EG_PST = [
    [  # pawn
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0],
    [  # knight
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64],
    [  # bishop
        -14, -21, -11,  -8, -7,  -9, -17, -24,
         -8,  -4,   7, -12, -3, -13,  -4, -14,
          2,  -8,   0,  -1, -2,   6,   0,   4,
         -3,   9,  12,   9, 14,  10,   3,   2,
         -6,   3,  13,  19,  7,  10,  -3,  -9,
        -12,  -3,   8,  10, 13,   3,  -7, -15,
        -14, -18,  -7,  -1,  4,  -9, -15, -27,
        -23,  -9, -23,  -5, -9, -16,  -5, -17],
    [  # rook
         13, 10, 18, 15, 12,  12,   8,   5,
         11, 13, 13, 11, -3,   3,   8,   3,
          7,  7,  7,  5,  4,  -3,  -5,  -3,
          4,  3, 13,  1,  2,   1,  -1,   2,
          3,  5,  8,  4, -5,  -6,  -8, -11,
         -4,  0, -5, -1, -7, -12,  -8, -16,
         -6, -6,  0,  2, -9,  -9, -11,  -3,
         -9,  2,  3, -1, -5, -13,   4, -20],
    [  # queen
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41],
    [  # king
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43],
]

# --- Precompute once at import: value + PST, with the sign baked in ----------
# MG_TABLE[(color, piece_type)][square]  (python-chess square, a1 = 0)
# White pieces are positive, Black pieces negative, so evaluate() only adds.
MG_TABLE = {}
EG_TABLE = {}

def _build_tables():
    for pt in range(1, 7):                      # PAWN..KING
        i = pt - 1
        for color in (chess.WHITE, chess.BLACK):
            sign = 1 if color == chess.WHITE else -1
            mg = [0] * 64
            eg = [0] * 64
            for sq in range(64):
                t = (sq ^ 56) if color == chess.WHITE else sq   # orientation fix
                mg[sq] = sign * (MG_VALUE[i] + MG_PST[i][t])
                eg[sq] = sign * (EG_VALUE[i] + EG_PST[i][t])
            MG_TABLE[(color, pt)] = mg
            EG_TABLE[(color, pt)] = eg

_build_tables()



# --- Your helper functions go here (game_phase, mop-up, etc.) ---------------



def evaluate(board: chess.Board) -> int:
    # TODO (Step 1): material only, using PIECE_VALUES.
    #score = 0
    #for piece in board.piece_map().values():
    #    value = PIECE_VALUES[piece.piece_type]
    #  score += value if piece.color == chess.WHITE else -value  
    # TODO (Step 2): add piece-square tables. + # TODO (Step 4): taper between midgame and endgame.
    mg = 0
    eg = 0
    phase = 0
    for sq, piece in board.piece_map().items():
        key = (piece.color, piece.piece_type)
        mg += MG_TABLE[key][sq]                
        eg += EG_TABLE[key][sq]                
        phase += PHASE_WEIGHT[piece.piece_type]
    mg_phase = min(phase, 24)                  
    eg_phase = 24 - mg_phase
    return (mg * mg_phase + eg * eg_phase) // 24
    # TODO (Step 5): mop-up endgame term.
    # TODO (Step 6): bishop pair, passed pawns.
    return score

def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    start = time.perf_counter()
    deadline = start + time_limit * 0.8       # keep a safety margin

    moves = list(board.legal_moves)

    # TODO: replace this with your own evaluation + search.
    # Tip: always keep a "best move so far", and return it if time runs out:
    #
    #     best = moves[0]
    #     for move in moves:
    #         if time.perf_counter() > deadline:
    #             break
    #         ... score the move, update best ...
    #     return best

    return random.choice(moves)
