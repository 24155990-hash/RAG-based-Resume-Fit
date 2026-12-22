import re

SKILLS = {
    "Python": ["python"], "Java": ["java"], "JavaScript": ["javascript"], "C++": ["c++"],
    "SQL": ["sql", "mysql", "postgresql", "sqlite"], "Git": ["git", "github"],
    "Docker": ["docker"], "Kubernetes": ["kubernetes"], "Linux": ["linux"],
    "AWS": ["aws", "amazon web services"], "Azure": ["azure"], "GCP": ["gcp", "google cloud"],
    "Machine Learning": ["machine learning"], "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"], "Computer Vision": ["computer vision"],
    "LLMs": ["llm", "llms", "large language model", "large language models"],
    "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "LangChain": ["langchain"], "Vector Databases": ["vector database", "vector databases", "chromadb", "faiss", "pinecone"],
    "PyTorch": ["pytorch"], "TensorFlow": ["tensorflow"], "scikit-learn": ["scikit-learn", "sklearn"],
    "Pandas": ["pandas"], "NumPy": ["numpy"], "Data Analysis": ["data analysis"],
    "Streamlit": ["streamlit"], "Flask": ["flask"], "FastAPI": ["fastapi"], "Django": ["django"],
    "REST APIs": ["rest api", "rest apis", "restful"], "React": ["react"], "HTML/CSS": ["html", "css"],
    "Testing": ["unit testing", "unit tests", "pytest"], "CI/CD": ["ci/cd", "github actions"],
    "Communication": ["communication"], "Teamwork": ["teamwork", "collaboration", "collaborated"],
}
PREFERRED_HEADING = re.compile(r"preferred|nice to have|good to have|bonus", re.I)
REQUIRED_HEADING = re.compile(r"required|requirements|must have|responsibilities", re.I)


def extract_skills(text):
    lowered = text.lower()
    return {
        skill for skill, aliases in SKILLS.items()
        if any(re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9+])", lowered) for alias in aliases)
    }


def extract_requirements(job_text):
    requirements, preferred = [], False
    lines = [line.strip() for line in job_text.splitlines() if line.strip()]
    has_bullets = any(line[0] in "-•*" for line in lines)
    for line in lines:
        is_bullet = line[0] in "-•*"
        if not is_bullet and len(line) < 60:
            if PREFERRED_HEADING.search(line):
                preferred = True
                continue
            if REQUIRED_HEADING.search(line):
                preferred = False
                continue
        if is_bullet or (not has_bullets and len(line) > 25):
            text = line.lstrip("-•* ").strip()
            optional = preferred or bool(PREFERRED_HEADING.search(text))
            requirements.append({"text": text, "weight": 0.5 if optional else 1.0})
    return requirements or [{"text": job_text.strip()[:500], "weight": 1.0}]


def semantic_credit(similarity):
    return min(1.0, max(0.0, (similarity - 0.2) / 0.4))


def analyse(resume_text, job_text, matches):
    resume_skills = extract_skills(resume_text)
    requirements = extract_requirements(job_text)
    weights = {}
    for requirement in requirements:
        for skill in extract_skills(requirement["text"]):
            weights[skill] = max(weights.get(skill, 0), requirement["weight"])
    for skill in extract_skills(job_text):
        weights.setdefault(skill, 1.0)
    matching = sorted(set(weights) & resume_skills)
    missing = sorted(set(weights) - resume_skills)
    total = sum(item["weight"] for item in requirements)
    semantic = sum(item["weight"] * semantic_credit(match[1]) for item, match in zip(requirements, matches)) / total
    coverage = sum(weights[skill] for skill in matching) / sum(weights.values()) if weights else None
    score = semantic if coverage is None else 0.7 * coverage + 0.3 * semantic
    evidence, gaps = [], []
    for item, (chunk, similarity) in zip(requirements, matches):
        needed = extract_skills(item["text"])
        shown = bool(needed & resume_skills) if needed else similarity >= 0.4
        if shown:
            evidence.append({"requirement": item["text"], "evidence": chunk, "similarity": round(similarity, 2)})
        else:
            gaps.append(item["text"])
    suggestions = [f"If you have used {skill}, show where: name the project, what you did and the outcome." for skill in missing[:5]]
    if not re.search(r"\d+\s*(%|percent|users|records|ms|seconds|hours)", resume_text, re.I):
        suggestions.append("Add measurable results to your projects, using only numbers you can defend.")
    if "project" not in resume_text.lower():
        suggestions.append("Add a Projects section that demonstrates the job's main requirements.")
    if gaps:
        suggestions.append("Address the requirements listed as not clearly demonstrated, only where truthful.")
    return {
        "score": round(100 * score), "skill_coverage": None if coverage is None else round(100 * coverage),
        "semantic_coverage": round(100 * semantic), "matching": matching, "missing": missing,
        "evidence": evidence, "gaps": gaps, "suggestions": suggestions,
    }
