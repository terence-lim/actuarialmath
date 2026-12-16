from math import isclose

from actuarialmath import LifeTable


def test_survival_endowment_second_moment():
    life = LifeTable().set_table(q={40: 0.25, 41: 1}).set_interest(i=.05)
    for moment in (1, 2):
        actual = life.A_x(40, t=1, benefit=lambda x, t: 0,
                          endowment=2, moment=moment)
        assert isclose(actual, .75 * (2 / 1.05) ** moment)
