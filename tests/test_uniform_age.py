from math import isclose

from actuarialmath import Uniform


def test_uniform_conditioning_age():
    life = Uniform(omega=100).set_interest(i=.05)
    assert life.e_x(40, s=10) == 25
    assert isclose(life.e_x(40, s=10, moment=life.VARIANCE), 50**2 / 12)
    assert isclose(life.e_x(40, t=10), 55 / 6)
    assert isclose(life.e_x(40, s=10, t=10), 9)
    assert life.e_x(40, s=10, t=60) == 25
    for moment in (1, 2):
        assert isclose(life.E_x(40, s=10, t=10, moment=moment),
                       .8 / 1.05**(10 * moment))
    assert life.E_x(40, s=10, t=50) == 0
