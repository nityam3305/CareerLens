import unittest
from pathlib import Path
import joblib
from analysis_tools import mask_role_names, extract_pdf, prepare_review_text, rank_roles

class TestExpandedModel(unittest.TestCase):
    def test_title_masking(self):
        self.assertNotIn("Frontend Developer", mask_role_names("Frontend Developer with React"))
        self.assertIn("React", mask_role_names("Frontend Developer with React"))
    def test_expanded_classes_and_prediction(self):
        model = joblib.load(Path(__file__).with_name("career_model_13.joblib"))
        self.assertEqual(len(model.classes_), 13)
        self.assertIn("Cloud Engineer", model.classes_)
        rankings = rank_roles(model, "Python Pandas statistics predictive modeling SQL")
        self.assertEqual(len(rankings), 3)
        self.assertTrue(all(role in model.classes_ for role, score in rankings))
    def test_pdf_extraction(self):
        import pymupdf
        doc=pymupdf.open(); page=doc.new_page()
        page.insert_text((72,72), "Skills\nPython SQL Pandas\nExperience\nBuilt forecasting models for data analysis.")
        pdf=doc.tobytes(); doc.close()
        text=prepare_review_text(extract_pdf(pdf))
        self.assertIn("Python",text)
        self.assertIn("forecasting",text)

if __name__ == "__main__": unittest.main()
