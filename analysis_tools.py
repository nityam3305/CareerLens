"""Small, inspectable components used by the CareerLens interface."""
import re
from pathlib import Path

ROLES = ("Data Scientist", "Machine Learning Engineer", "Security Specialist", "System Administrator", "Networking Specialist", "DB Administrator", "Frontend Developer", "Backend Developer", "Full Stack Developer", "Data Analyst", "DevOps Engineer", "Cloud Engineer", "Data Engineer")
SKILLS = {
    "Python": ("python",), "Java": ("java",), "JavaScript": ("javascript",),
    "TypeScript": ("typescript",), "C++": ("c++",), "C#": ("c#",),
    "SQL": ("sql",), "PostgreSQL": ("postgresql", "postgres"), "MySQL": ("mysql",),
    "MongoDB": ("mongodb",), "Git": ("git",), "GitLab": ("gitlab",),
    "Docker": ("docker",), "Kubernetes": ("kubernetes",), "Linux": ("linux",),
    "AWS": ("aws", "amazon web services"), "Azure": ("azure",),
    "Machine learning": ("machine learning",), "Deep learning": ("deep learning",),
    "PyTorch": ("pytorch",), "TensorFlow": ("tensorflow",), "Pandas": ("pandas",),
    "Scikit-learn": ("scikit-learn", "sklearn"), "Networking": ("networking",),
    "Cybersecurity": ("cybersecurity", "cyber security"), "React": ("react", "react.js"),
    "Node.js": ("node.js", "nodejs"), "CI/CD": ("ci/cd",), "Ansible": ("ansible",),
    "Power BI": ("power bi",), "Tableau": ("tableau",), "Excel": ("excel",),
}
HEADINGS = {"skills", "technical skills", "technical skills and tools", "skills and technologies", "technologies", "experience", "work experience", "professional experience", "employment", "projects", "academic projects", "personal projects", "project experience"}
STOP_HEADINGS = {"education", "certifications", "certificates", "awards", "interests", "languages", "references", "contact", "personal details", "summary", "profile", "objective"}

def extract_pdf(data):
    import pymupdf as fitz
    if not data or len(data) > 5 * 1024 * 1024:
        raise ValueError("Choose a PDF no larger than 5 MB.")
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("Password-protected PDFs are not supported.")
            if len(doc) > 20:
                raise ValueError("Please use a resume of 20 pages or fewer.")
            result = "\n".join(page.get_text(sort=True) for page in doc)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not read this PDF. Check that it is a valid PDF.") from exc
    if len(re.sub(r"\s", "", result)) < 40:
        raise ValueError("Very little text was found. Scanned image PDFs need OCR, which is not available here.")
    return result

def mask_role_names(text):
    aliases = list(ROLES) + ["frontend engineer", "backend engineer", "security engineer", "network engineer", "database administrator", "systems administrator", "full-stack developer"]
    for role in sorted(aliases, key=len, reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(role) + r"(?!\w)", " ", text, flags=re.I)
    return text

def prepare_review_text(text):
    # Only known sections are selected; no fallback to the whole resume.
    lines = []
    active = False
    for line in text.splitlines():
        line = line.strip()
        heading = re.sub(r"\s+", " ", line.lower().strip(" :-—"))
        if heading in HEADINGS:
            active = True
            continue
        if heading in STOP_HEADINGS:
            active = False
            continue
        # A common resume layout places the section content after a colon.
        # Only recognize explicitly named headings so ordinary prose does not
        # accidentally turn extraction on or off.
        prefix, separator, content = line.partition(":")
        inline_heading = re.sub(r"\s+", " ", prefix.lower().strip())
        if separator and inline_heading in HEADINGS:
            active = True
            if content.strip():
                lines.append(content.strip())
            continue
        if separator and inline_heading in STOP_HEADINGS:
            active = False
            continue
        if active and line:
            lines.append(line)
    result = "\n".join(lines)
    result = re.sub(r"[\w.+-]+@[\w.-]+\.\w+", " ", result)
    result = re.sub(r"(?<!\w)\+?\d[\d ()-]{7,}\d", " ", result)
    return mask_role_names(result).strip()

def extract_skills(text):
    found = []
    for name, variants in SKILLS.items():
        if any(re.search(r"(?<![\w+#])" + re.escape(v) + r"(?![\w+#])", text, flags=re.I) for v in variants):
            found.append(name)
    return found

def rank_roles(model, text):
    if not text.strip():
        raise ValueError("Add some career-related text before analyzing.")
    text = mask_role_names(text)
    vectorizer = model.named_steps["tfidfvectorizer"]
    if vectorizer.transform([text]).nnz == 0:
        raise ValueError("No known model vocabulary was found. Add more relevant experience or skills.")
    scores = model.predict_proba([text])[0]
    order = scores.argsort()[::-1][:3]
    return [(str(model.classes_[i]), float(scores[i])) for i in order]


def prediction_evidence(model, text, role, limit=5):
    """Show observed terms that contribute positively to a role's model score.

    These are model features, not proof of a user's ability or a causal explanation.
    """
    vectorizer = model.named_steps['tfidfvectorizer']
    classifier = model.named_steps['logisticregression']
    role_index = list(model.classes_).index(role)
    vector = vectorizer.transform([mask_role_names(text)]).tocsr()
    features = vectorizer.get_feature_names_out()
    contributions = vector.data * classifier.coef_[role_index, vector.indices]
    ranked = sorted(zip(contributions, vector.indices), reverse=True)
    return [str(features[index]) for value, index in ranked if value > 0][:limit]


def recognized_word_count(model, text):
    """Count distinct in-vocabulary words, not n-grams or model confidence."""
    vectorizer = model.named_steps['tfidfvectorizer']
    analyzer = vectorizer.build_analyzer()
    vocabulary = vectorizer.vocabulary_
    return len({term for term in analyzer(mask_role_names(text))
                if ' ' not in term and term in vocabulary})
