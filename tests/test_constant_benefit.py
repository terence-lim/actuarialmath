from math import isclose

from actuarialmath import ConstantForce


def test_continuous_whole_life_moments_include_benefit():
    life = ConstantForce(mu=.02).set_interest(delta=.03)
    for benefit in (0, 1, 100000):
        for moment in (1, 2):
            actual = life.whole_life_insurance(
                35, b=benefit, moment=moment, discrete=False)
            expected = benefit ** moment * .02 / (.02 + moment * .03)
            assert isclose(actual, expected)
