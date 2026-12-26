"""Five positive semidefinite operator families evaluated in Section 6.2."""

from . import digits, elliptic, grid, ridge, wine

OPERATORS = {
    "wine": wine,
    "ridge": ridge,
    "digits": digits,
    "grid": grid,
    "pde": elliptic,
}

__all__ = ["OPERATORS", "digits", "elliptic", "grid", "ridge", "wine"]
