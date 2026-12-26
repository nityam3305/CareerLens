import csv
import unittest
import numpy as np
from career_evidence import ROLE_CODES, EvidenceIndex, build_documents, find_skills, match_term, occupation_data, occupation_tech

class EvidenceTests(unittest.TestCase):
    def test_all_role_codes_exist(self):
        occupations=occupation_data()
        self.assertEqual(len(ROLE_CODES),13)
        self.assertTrue(all(code in occupations for code in ROLE_CODES.values()))
    def test_skill_boundaries(self):
        skills=find_skills("Python, JavaScript, C++, scikit-learn and PostgreSQL")
        self.assertIn("Python",skills); self.assertIn("C++",skills)
        self.assertNotIn("Java",skills); self.assertNotIn("C",skills)
        self.assertIn("C", find_skills("Languages: C/C++, Python"))
        self.assertNotIn("C", find_skills("Section c describes the project"))
    def test_gap_is_not_a_claim_of_incompetence(self):
        found={x['name']:x for x in occupation_tech('15-2051.00','Python')}
        self.assertTrue(found['Python']['mentioned'])
        self.assertFalse(found['Pandas']['mentioned'])
        self.assertTrue(found['Pandas']['in_demand'])
        self.assertTrue(found['Pandas']['examples'])
    def test_index_has_matching_real_source_records(self):
        idx=EvidenceIndex(); expected={d['id']:d for d in build_documents()}
        self.assertEqual(len(idx.docs),len(expected))
        for doc in idx.docs:
            self.assertIn(doc['id'],expected)
            self.assertEqual(doc['text'],expected[doc['id']]['text'])
            self.assertIn(doc['code'],doc['url'])
        self.assertEqual(idx.vectors.shape,(len(idx.docs),384))
        self.assertTrue(np.allclose(np.linalg.norm(idx.vectors,axis=1),1,atol=1e-3))
    def test_retrieval_scope_and_unrelated_query(self):
        idx=EvidenceIndex()
        hits=idx.search('analyzing data and building predictive models',code='15-2051.00',k=3)
        self.assertTrue(hits)
        self.assertTrue(all(h['code']=='15-2051.00' and h['text'] for h in hits))
        self.assertEqual(idx.search('How should I bake a chocolate cake?',code='15-2051.00'),[])
        self.assertEqual(idx.search('',code='15-2051.00'),[])

if __name__=='__main__': unittest.main()
