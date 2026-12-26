import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class AppIntegrationTests(unittest.TestCase):
    def test_sample_analysis_and_cited_retrieval(self):
        app=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=60).run()
        self.assertFalse(app.exception)
        app.radio[0].set_value('Use a sample').run()
        self.assertFalse(app.exception)
        next(x for x in app.button if x.label=='Analyze resume').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),3)
        self.assertEqual(app.selectbox[0].value,'Data Scientist')
        app.text_input[0].input('What tasks do data scientists perform?')
        next(x for x in app.button if x.label=='Find evidence').click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any('Source:' in x.value and 'onetonline.org' in x.value for x in app.markdown))
        self.assertTrue(any('O*NET 31.1 source data' in x.value for x in app.markdown))

    def test_changed_resume_hides_old_recommendations(self):
        app=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=60).run()
        app.radio[0].set_value('Use a sample').run()
        next(x for x in app.button if x.label=='Analyze resume').click().run()
        self.assertEqual(len(app.metric),3)
        app.text_area[0].input('Linux server infrastructure patching backup').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),0)
        self.assertTrue(any('changed since the last analysis' in x.value for x in app.warning))
        next(x for x in app.button if x.label=='Analyze resume').click().run()
        self.assertEqual(len(app.metric),3)
    
if __name__=='__main__': unittest.main()
