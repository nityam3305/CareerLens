from pathlib import Path
import hashlib
import joblib
import streamlit as st
from analysis_tools import extract_pdf, prepare_review_text, rank_roles, prediction_evidence, recognized_word_count
from career_evidence import ROLE_CODES, SKILL_ALIASES, EvidenceIndex, find_skills, occupation_data, occupation_tech

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="CareerLens", page_icon="🔎", layout="wide")
st.title("🔎 CareerLens")
st.caption("Explore career directions and the skills mentioned in your resume.")
st.info("Career guidance prototype: predictions are based on synthetic training data, are not validated on real resumes, and must not be used for hiring decisions.")

@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'career_model_13.joblib')

@st.cache_resource
def load_evidence():
    return EvidenceIndex()

@st.cache_data
def load_occupations():
    return occupation_data()

try:
    model=load_model()
    occupations=load_occupations()
    if set(str(x) for x in model.classes_) != set(ROLE_CODES):
        raise ValueError('Career categories do not match the O*NET mapping.')
except Exception as exc:
    st.error(f"Could not load the model or occupation data: {exc}")
    st.stop()

with st.expander("See all 13 career categories"):
    st.write(', '.join(sorted(ROLE_CODES)))

st.subheader("1. Add a resume")
st.caption("Privacy: Uploaded PDFs are sent to the server running this app for processing. Avoid sensitive information; use the fictional sample if you prefer. The app does not intentionally save uploaded resumes.")
source=st.radio("Choose an input", ["Upload PDF", "Use a sample"], horizontal=True)
if source=="Upload PDF":
    upload=st.file_uploader("Upload a text-based PDF resume",type=['pdf'],help="Maximum 5 MB and 20 pages. Scanned image PDFs need OCR and are not supported.")
    data=upload.getvalue() if upload else None
else:
    data=(ROOT/'data'/'demo_resume.pdf').read_bytes()
    st.caption("Using a fictional sample resume. No account or paid API is needed.")

if data:
    file_id=hashlib.sha256(data).hexdigest()
    if st.session_state.get('file_id') != file_id or 'review_text' not in st.session_state:
        try:
            raw=extract_pdf(data)
            st.session_state['review_text']=prepare_review_text(raw)
            st.session_state['file_id']=file_id
            st.session_state.pop('report',None)
            st.session_state.pop('answer',None)
            st.session_state.pop('confirmed_skills',None)
        except ValueError as exc:
            st.error(str(exc)); st.stop()
    st.subheader("2. Review the extracted text")
    st.caption("Check the extraction and remove any personal information. Section detection and role-name masking are imperfect, and columns may read out of order.")
    if not st.session_state['review_text']:
        st.warning("No familiar section headings were found. Paste skills, experience and projects below.")
    review=st.text_area("Career-related text",key='review_text',height=220,max_chars=30000)
    if st.button("Analyze resume",type='primary'):
        try:
            ranking=rank_roles(model,review)
            st.session_state['report']={'file_id':file_id,'text':review,'ranking':ranking}
            st.session_state['confirmed_skills']=find_skills(review)
            st.session_state.pop('answer',None)
        except ValueError as exc: st.warning(str(exc))

    report=st.session_state.get('report')
    if report and report['file_id']==file_id and review!=report['text']:
        st.warning("The text has changed since the last analysis. Select Analyze resume again to see updated results.")
    if report and report['file_id']==file_id and review==report['text']:
        st.divider(); st.subheader("3. Career areas to explore")
        st.caption("Ranked suggestions across 13 categories. They are not a measure of ability or a guarantee of suitability.")
        word_count=recognized_word_count(model,report['text'])
        if word_count < 10:
            st.warning('This text contains few words recognized by the model. Add details about projects, tools and experience; these suggestions may be unreliable.')
        cols=st.columns(3)
        for index,(col,(role,score)) in enumerate(zip(cols,report['ranking']),1):
            with col:
                st.metric(role, f'#{index}')
                terms=prediction_evidence(model,report['text'],role)
                st.caption('Terms influencing this suggestion: '+(', '.join(terms) if terms else 'No positive terms identified.'))
        st.caption('These are matching model features, not proof of proficiency or a complete explanation.')
        found=find_skills(report['text'])
        st.subheader("4. Review your skills")
        st.caption("Matches are suggestions from a limited dictionary. Add skills the parser missed or remove incorrect matches.")
        selected=st.multiselect('Skills mentioned or confirmed by you', sorted(SKILL_ALIASES), key='confirmed_skills')
        if not selected: st.info("No skills selected yet. Add some to get a more useful comparison.")
        st.divider(); st.subheader("5. Explore an occupation")
        choices=[x[0] for x in report['ranking']]+[x for x in sorted(ROLE_CODES) if x not in {r for r,_ in report['ranking']}]
        role=st.selectbox('Career area',choices)
        code=ROLE_CODES[role]; occupation=occupations[code]
        st.write(f"**Related O*NET occupation:** {occupation['Title']} ({code})")
        st.caption("This is an approximate crosswalk: an O*NET occupation can cover several related job titles. The data describes U.S. occupations.")
        st.write(occupation['Description'])
        st.markdown(f"[View occupation on O*NET OnLine](https://www.onetonline.org/link/summary/{code})")
        tech=occupation_tech(code,report['text'])
        for item in tech: item['mentioned']=item['name'] in set(selected)
        relevant=[x for x in tech if x['in_demand']]
        if not relevant: relevant=tech
        st.markdown('**Software skills to review**')
        st.caption("These are selected examples associated with the mapped O*NET occupation, not job requirements. Not mentioned means the term was not selected, not that you lack the skill.")
        matched=[x for x in relevant if x['mentioned']]
        missing=[x for x in relevant if not x['mentioned']]
        left,right=st.columns(2)
        with left:
            st.write('**Selected skills that appear in O*NET:**')
            st.write(', '.join(x['name'] for x in matched) if matched else 'None selected from this list.')
        with right:
            st.write('**Not mentioned — explore if relevant:**')
            st.write(', '.join(x['name'] for x in missing) if missing else 'No unselected items from this list.')
        with st.expander('See source examples for these skills'):
            for item in relevant:
                examples='; '.join(item['examples'][:2])
                st.write(f"**{item['name']}**: {examples} — {'in demand' if item['in_demand'] else 'listed'}")
            st.markdown('[O*NET Software Skills data](https://www.onetcenter.org/dictionary/31.1/csv/software_skills.html)')
        st.divider(); st.subheader('6. Ask about this occupation')
        st.caption('Search uses local semantic embeddings. The answer is assembled from retrieved O*NET passages; no text-generating model or external API is used.')
        with st.form('evidence_search'):
            question=st.text_input('Your question', placeholder='What kinds of tasks do people in this occupation perform?',max_chars=500)
            submitted=st.form_submit_button('Find evidence')
        if submitted:
            if not question.strip(): st.warning('Enter a question to search the occupation data.')
            else:
                try:
                    hits=load_evidence().search(question,code=code,k=3)
                    st.session_state['answer']={'code':code,'question':question,'hits':hits}
                except Exception as exc: st.error(f'Evidence search could not start: {exc}')
        answer=st.session_state.get('answer')
        if answer and answer['code']==code:
            if not answer['hits']:
                st.info('No sufficiently similar evidence was found. Try rephrasing or choosing another occupation.')
            else:
                st.write('**Relevant O*NET passages**')
                for hit in answer['hits']:
                    st.markdown(f"> {hit['text']}")
                    source_files={'description':'occupation_data.csv','task':'task_statements.csv','software':'software_skills.csv'}
                    source_url='https://www.onetcenter.org/dl_files/database/db_31_1_csv/'+source_files[hit['kind']]
                    st.markdown(f"[Source: {hit['title']} — {hit['source']}]({hit['url']}) · [O*NET 31.1 source data]({source_url})")
                st.caption('Passages are retrieved by semantic similarity and may not fully answer the question. Verify the linked source.')

st.divider()
with st.expander('About the model and evaluation'):
    st.write('The 13-role classifier uses TF-IDF and Logistic Regression trained on synthetic records from two datasets. Scores are exploratory; no independent real-resume accuracy has been established.')
    st.write('On 26 manually written fictional examples, top-1 accuracy was 25/26 and top-3 included the expected role in 26/26. These examples are a small developer-authored sanity check, not a representative benchmark.')
    st.write('Retrieval evaluation: 16 developer-authored questions, occupation Hit@5 16/16 and MRR@5 0.938. This checks occupation-code matches, not whether each returned passage fully answers the question.')
st.caption('Includes adapted information from the O*NET 31.1 Database by the U.S. Department of Labor, Employment and Training Administration, used under CC BY 4.0. O*NET® is a trademark of USDOL/ETA. The role mapping, selection and presentation are CareerLens modifications; USDOL/ETA has not endorsed them.')
st.markdown('[O*NET Database](https://www.onetcenter.org/database.html) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)')
st.caption('Resume text stays in this app session on the server and is not intentionally saved. Close the session when finished.')
