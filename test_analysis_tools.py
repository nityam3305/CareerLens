import unittest
from analysis_tools import extract_skills, prepare_review_text, rank_roles

class TestResumeAnalysis(unittest.TestCase):
    def test_skills_boundaries_and_punctuation(self):
        skills = extract_skills("Python, C++, C#, CI/CD, GitLab, PostgreSQL")
        self.assertEqual(skills, ["Python", "C++", "C#", "PostgreSQL", "GitLab", "CI/CD"])
        self.assertNotIn("Java", extract_skills("JavaScript"))
        self.assertNotIn("Git", extract_skills("GitLab"))

    def test_only_recognized_sections_and_mask_role(self):
        text = "Name\nJane Example\nSkills\nPython SQL\nExperience\nData Scientist building models\nEducation\nBSc"
        result = prepare_review_text(text)
        self.assertNotIn("Jane Example", result)
        self.assertNotIn("Data Scientist", result)
        self.assertNotIn("BSc", result)
        self.assertIn("Python SQL", result)

    def test_unknown_layout_does_not_expose_whole_resume(self):
        self.assertEqual(prepare_review_text("Jane Example\nPython"), "")

    def test_inline_sections_include_skills_and_exclude_education(self):
        text = "Jane Example\nSkills: Python, SQL\nProjects: Forecasting model\nEducation: B.Tech\nPrivate details"
        result = prepare_review_text(text)
        self.assertIn("Python, SQL", result)
        self.assertIn("Forecasting model", result)
        self.assertNotIn("B.Tech", result)
        self.assertNotIn("Private details", result)

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            rank_roles(None, "  ")

if __name__ == "__main__":
    unittest.main()
