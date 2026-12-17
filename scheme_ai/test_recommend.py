"""Unit tests for conservative profile matching; no network calls needed."""
import unittest
from unittest.mock import patch

from .catalog import Record
from .recommend import Profile, evaluate_scheme, evaluate_vacancy, field_match, recommend


def profile(**changes):
    values = dict(
        age=22, education="Graduate", field_of_study="CSE",
        domicile="Uttar Pradesh", employment="Unemployed",
        goal="Jobs, training and internships", annual_family_income=None,
    )
    values.update(changes)
    return Profile(**values)


class RecommendationTests(unittest.TestCase):
    def test_cse_abbreviation(self):
        self.assertTrue(field_match("CSE", "B.Tech Computer Science"))
        self.assertFalse(field_match("CSE", "B.Tech Civil Engineering"))
        self.assertFalse(field_match("IT", "it must be a degree"))
        self.assertTrue(field_match("IT", "BTech IT"))

    def test_age_limit_inclusive(self):
        r = Record("SCH001", "scheme", "Training", {
            "category": "Skills & Employment", "state": "All India",
            "min_age": 18, "max_age": 25,
        })
        self.assertEqual(evaluate_scheme(r, profile(age=25)).label, "Potentially relevant")
        self.assertEqual(evaluate_scheme(r, profile(age=26)).label, "Outside recorded criteria")

    def test_domicile(self):
        r = Record("SCH001", "scheme", "State scheme", {
            "category": "Skills & Employment", "state": "Bihar",
        })
        self.assertTrue(evaluate_scheme(r, profile()).conflicts)
        self.assertFalse(evaluate_scheme(r, profile(domicile="Not specified")).conflicts)

    def test_student_and_income(self):
        r = Record("SCH001", "scheme", "Scholarship", {
            "category": "Scholarships", "state": "All India",
            "education": ["Undergraduate"], "employment_status": "Student",
            "max_family_income": 450000,
        })
        self.assertTrue(evaluate_scheme(r, profile()).conflicts)
        p = profile(education="Undergraduate", employment="Student", annual_family_income=450000)
        self.assertFalse(evaluate_scheme(r, p).conflicts)
        p = profile(education="Undergraduate", employment="Student", annual_family_income=450001)
        self.assertTrue(evaluate_scheme(r, p).conflicts)

    @patch("scheme_ai.recommend.vacancy_status", return_value="open")
    def test_specific_qualification_ranks_higher(self, _status):
        open_cse = Record("VAC001", "vacancy", "Engineer", {
            "qualification": ["BE/BTech Computer Science"], "min_age": 18, "max_age": 30,
        })
        open_civil = Record("VAC002", "vacancy", "Engineer", {
            "qualification": ["BE/BTech Civil"], "min_age": 18, "max_age": 30,
        })
        cse, civil = [evaluate_vacancy(r, profile()) for r in (open_cse, open_civil)]
        self.assertGreater(cse.score, civil.score)
        self.assertTrue(civil.review)
        self.assertEqual(civil.label, "Needs more information")
        self.assertEqual(cse.label, "Potentially relevant")

    @patch("scheme_ai.recommend.vacancy_status", side_effect=lambda r: r.data.get("status"))
    def test_open_only_excludes_closed(self, _status):
        records = [
            Record("VAC001", "vacancy", "Engineer", {"status": "open", "qualification": ["BTech Computer Science"]}),
            Record("VAC002", "vacancy", "Closed", {"status": "closed", "qualification": ["BTech CSE"]}),
        ]
        _, matches = recommend(records, profile(), open_only=True)
        self.assertEqual([r.record.id for r in matches], ["VAC001"])
        _, matches = recommend(records, profile(), open_only=False)
        self.assertEqual(len(matches), 2)

    @patch("scheme_ai.recommend.vacancy_status", return_value="open")
    def test_missing_qualification_not_assumed_eligible(self, _status):
        r = Record("VAC001", "vacancy", "Unknown", {})
        result = evaluate_vacancy(r, profile())
        self.assertEqual(result.label, "Needs more information")
        self.assertFalse(result.conflicts)


if __name__ == "__main__":
    unittest.main()
