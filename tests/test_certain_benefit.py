from math import isclose

from actuarialmath import SULT


def test_certain_life_annuity_scales_guarantee_and_deferred_benefit():
    life = SULT(i=0.05)
    guaranteed = sum(1.05 ** -k for k in range(7))
    contingent = sum(life.p_x(70, t=k) * 1.05 ** -k for k in range(7, 27))
    for benefit in (0, 1, 5000):
        actual = life.certain_life_annuity(x=70, u=7, t=20, b=benefit)
        assert isclose(actual, benefit * (guaranteed + contingent))
