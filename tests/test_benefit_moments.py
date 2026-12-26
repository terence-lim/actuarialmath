"""Small independent cash-flow checks for insurance moments."""
import math
import unittest

from scipy.integrate import quad

from actuarialmath import ConstantForce, LifeTable, Mthly, UDD


class BenefitMoments(unittest.TestCase):
    def setUp(self):
        self.life = LifeTable().set_table(q={40: .25, 41: .5, 42: 1}).set_interest(i=.05)
        self.force = ConstantForce(mu=.02).set_interest(delta=.03)

    def test_limited_lifetime_variance(self):
        life = self.force
        for t in (0, 1, 10):
            # Include the mass of survivors at the truncation point.
            def moment(k):
                return (quad(lambda y: y**k * .02 * math.exp(-.02*y), 0, t)[0]
                        + t**k * math.exp(-.02*t))
            self.assertAlmostEqual(life.e_x(40, t=t, moment=life.VARIANCE),
                                   moment(2) - moment(1)**2)
        self.assertAlmostEqual(life.e_x(40, moment=life.VARIANCE), 2500)

    def test_pure_endowment_variance(self):
        life = self.force
        self.assertEqual(life.E_x(40, t=0, endowment=10, moment=2), 100)
        for t in (0, 10):
            p = math.exp(-.02*t)
            amount = 100000 * math.exp(-.03*t)
            self.assertTrue(math.isclose(
                life.E_x(40, t=t, endowment=100000, moment=life.VARIANCE),
                amount**2 * p * (1-p)))

    def test_deferred_coverage(self):
        m = Mthly(m=2, life=self.life)
        # Only deaths in the second year qualify, half in each half-year.
        for k in (1, 2):
            expected = sum(.1875 * (100000 / 1.05**time)**k for time in (1.5, 2))
            self.assertTrue(math.isclose(
                m.A_x(40, u=1, t=1, benefit=lambda x, t: 100000, moment=k),
                expected))
        self.assertEqual(m.A_x(40, u=1, t=0), 0)

    def test_udd_monthly_amount(self):
        m = UDD(m=12, life=self.life)
        for k in (1, 2):
            expected = sum(p/12 * (100000 / 1.05**(year + month/12))**k
                           for year, p in enumerate((.25, .375, .375))
                           for month in range(1, 13))
            self.assertTrue(math.isclose(
                m.whole_life_insurance(40, b=100000, moment=k), expected))

        term_second = sum(.25/12 * (100000 / 1.05**(month/12))**2
                          for month in range(1, 13))
        self.assertTrue(math.isclose(
            m.term_insurance(40, t=1, b=100000, moment=2), term_second))

    def test_term_variance(self):
        life = self.life
        expected = .25 * .75 * (100000 / 1.05)**2
        self.assertTrue(math.isclose(
            life.term_insurance(40, t=1, b=100000, moment=life.VARIANCE), expected))


if __name__ == '__main__':
    unittest.main(argv=['test_benefit_moments'])
