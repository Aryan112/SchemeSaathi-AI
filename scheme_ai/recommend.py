"""Explainable profile-based discovery, not an official eligibility decision."""
import re
from dataclasses import dataclass, field

from .catalog import Record, vacancy_status


EDUCATION = [
    "Not specified", "Below class 10", "10th Pass", "11th Pass",
    "12th Pass", "12th Vocational", "Diploma", "Undergraduate",
    "Graduate", "Postgraduate", "Doctorate",
]

EMPLOYMENT = ["Not specified", "Student", "Unemployed", "Employed", "Self-employed"]

GOALS = {
    "Any scheme": set(),
    "Jobs, training and internships": {"Skills & Employment", "Apprenticeship", "Employment"},
    "Education and scholarships": {"Education Loans", "Scholarships"},
    "Business and entrepreneurship": {"Business & Entrepreneurship"},
    "Competitive exam preparation": {"Exam Preparation"},
}

LEVEL_PATTERNS = {
    "Below class 10": r"\b(?:class viii|class 8|8th pass|eighth standard)\b",
    "10th Pass": r"\b(?:10th|class x|class 10|matriculation|secondary school)\b",
    "11th Pass": r"\b(?:11th|class xi|class 11)\b",
    "12th Pass": r"\b(?:12th|class xii|class 12|higher secondary|senior secondary)\b",
    "12th Vocational": r"\b(?:12th vocational|vocational)\b",
    "Diploma": r"\bdiploma\b",
    "Undergraduate": r"\b(?:undergraduate|final.year|appearing)\b",
    "Graduate": r"\b(?:graduate|bachelor(?:s)?|btech|bsc|bcom|ba|bca|bpharm)\b",
    "Postgraduate": r"\b(?:postgraduate|master(?:s)?|mtech|msc|mcom|ma|mba|mca|mpharm)\b",
    "Doctorate": r"\b(?:phd|doctorate|doctoral)\b",
}

FIELD_ALIASES = {
    "computer science": ["cse", "computer science", "computer engineering", "computer science engineering"],
    "information technology": ["it", "information technology"],
    "electronics": ["ece", "electronics", "electronics and communication", "electronics communication"],
    "electrical": ["eee", "electrical", "electrical engineering"],
    "mechanical": ["mech", "mechanical", "mechanical engineering"],
    "civil": ["civil", "civil engineering"],
    "data science": ["data science", "data analytics"],
    "artificial intelligence": ["ai", "artificial intelligence", "machine learning"],
}


@dataclass(frozen=True)
class Profile:
    age: int
    education: str
    field_of_study: str
    domicile: str
    employment: str
    goal: str
    annual_family_income: int | None = None


@dataclass
class Recommendation:
    record: Record
    score: int = 0
    matches: list[str] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    status: str | None = None
    relevance_signal: bool = False

    @property
    def label(self):
        if self.conflicts:
            return "Outside recorded criteria"
        if self.relevance_signal:
            return "Potentially relevant"
        return "Needs more information"


def normalize(text):
    value = str(text or "").casefold()
    value = re.sub(r"\bb\s*\.\s*tech\.?\b", "btech", value)
    value = re.sub(r"\bb\s*\.\s*e\.?\b", "be", value)
    value = re.sub(r"\bm\s*\.\s*tech\.?\b", "mtech", value)
    value = re.sub(r"\bm\s*\.\s*e\.?\b", "me", value)
    value = re.sub(r"[’']", "", value)
    return " ".join(re.findall(r"\w+", value))


def as_text(value):
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    return str(value or "")


def field_match(field_of_study, qualification):
    field = normalize(field_of_study)
    text = normalize(qualification)
    if not field or not text:
        return False
    variants = {field}
    for group in FIELD_ALIASES.values():
        if field in {normalize(alias) for alias in group}:
            variants.update(normalize(alias) for alias in group)
    for variant in variants:
        if variant == "it":
            # Match the degree abbreviation, not the English pronoun "it".
            if re.search(r"(?<!\w)IT(?!\w)", qualification):
                return True
        elif re.search(r"(?<!\w)" + re.escape(variant) + r"(?!\w)", text):
            return True
    return False


def check_age(profile, result):
    data = result.record.data
    low, high = data.get("min_age"), data.get("max_age")
    known_low = type(low) is int
    known_high = type(high) is int
    if (known_low and profile.age < low) or (known_high and profile.age > high):
        result.conflicts.append("Your age is outside the stored general age limit; check cut-off dates and any permitted relaxations.")
    elif known_low or known_high:
        result.matches.append("Your age is consistent with the recorded general age bounds.")
        result.score += 1
        result.review.append("Confirm age on the official cut-off date and any missing limits.")
    else:
        result.review.append("Age requirements are not fully structured in the catalog; check the notice.")


def evaluate_scheme(record, profile):
    result = Recommendation(record)
    data = record.data
    categories = GOALS.get(profile.goal, set())
    if categories and data.get("category") in categories:
        result.score += 5
        result.relevance_signal = True
        result.matches.append("Scheme category matches your chosen goal.")
    elif categories:
        result.review.append("Scheme category differs from your selected goal.")

    state = data.get("state")
    if state == "All India":
        result.matches.append("Listed as an All India scheme; other local rules may apply.")
    elif state and profile.domicile == "Not specified":
        result.review.append(f"Scheme is listed for {state}; confirm domicile or location rules.")
    elif state and normalize(state) != normalize(profile.domicile):
        result.conflicts.append(f"Scheme is listed for {state}, different from your selected domicile.")
    elif state:
        result.matches.append("Listed state matches your selected domicile.")
        result.score += 2
    else:
        result.review.append("Applicable state is not recorded.")

    check_age(profile, result)
    education = data.get("education")
    if isinstance(education, list) and education:
        if profile.education == "Not specified":
            result.review.append("Education must be checked against the listed requirements.")
        elif normalize(profile.education) in {normalize(level) for level in education}:
            result.matches.append("Your education label appears in the recorded scheme categories.")
            result.score += 3
            result.relevance_signal = True
        else:
            result.conflicts.append("Your education label is not among the recorded target categories. Verify official rules.")
    else:
        result.review.append("Course, study year or education requirements need manual review.")

    employment = data.get("employment_status")
    if employment and profile.employment != "Not specified":
        if normalize(employment) == normalize(profile.employment):
            result.score += 2
            result.matches.append("Employment status matches the recorded target.")
            result.relevance_signal = True
        else:
            result.conflicts.append(f"Recorded target employment status is {employment}; verify which applicant categories qualify.")
    elif employment:
        result.review.append(f"Confirm the recorded employment requirement: {employment}.")

    cap = data.get("max_family_income")
    if type(cap) is int and cap >= 0:
        if profile.annual_family_income is None:
            result.review.append("A family-income ceiling is recorded; income was not supplied.")
        elif profile.annual_family_income <= cap:
            result.matches.append("Provided family income is within the stored ceiling.")
            result.score += 1
        else:
            result.conflicts.append("Provided family income exceeds the stored ceiling; verify the current scheme rules.")

    result.review.append("Check all official eligibility conditions, application availability and source date; this is not an eligibility approval.")
    return result


def evaluate_vacancy(record, profile):
    result = Recommendation(record, status=vacancy_status(record))
    data = record.data
    if result.status == "open":
        result.score += 2
        result.matches.append("Application status is open according to the saved notice.")
    else:
        result.review.append(f"Stored notice status: {result.status.replace('_', ' ')}. Check the official recruitment portal.")

    check_age(profile, result)
    qualification = as_text(data.get("qualification"))
    if not qualification:
        result.review.append("No qualification text is recorded; consult the official notice.")
        return result

    phrase = normalize(qualification)
    pattern = LEVEL_PATTERNS.get(profile.education)
    level_hit = bool(pattern and re.search(pattern, phrase))
    # Uppercase degree abbreviations should not match common lowercase verbs.
    if profile.education == "Graduate" and re.search(r"(?<!\w)B\.?E\.?(?!\w)", qualification):
        level_hit = True
    if profile.education == "Postgraduate" and re.search(r"(?<!\w)M\.?E\.?(?!\w)", qualification):
        level_hit = True
    subject_hit = field_match(profile.field_of_study, qualification)
    if subject_hit:
        result.matches.append("The listed qualification mentions your field or a related search term.")
        result.score += 6
    elif profile.field_of_study:
        result.review.append("Your field was not explicitly matched in the listed qualification text.")
    if level_hit:
        result.matches.append("The qualification text contains your selected education-level terminology.")
        result.score += 3
    elif profile.education != "Not specified":
        result.review.append("Your education-level terminology was not explicitly matched; equivalence or another post may apply.")
    else:
        result.review.append("No education level was provided.")
    # A degree-level match alone is weak when a specialization was supplied.
    # General graduate recruitment and explicitly unrestricted disciplines are
    # useful candidates; otherwise the field must be checked manually.
    general_degree = bool(
        re.search(r"\bany (?:discipline|stream|subject)\b", phrase)
        or re.search(r"\bgraduate degree(?: or equivalent)?\s*(?:[.;,]|$)", qualification, re.I)
    )
    result.relevance_signal = (
        (subject_hit and (level_hit or profile.education == "Not specified"))
        or (level_hit and (not profile.field_of_study or general_degree))
    )
    result.review.append("Verify the exact accepted degrees, branch, experience and post-specific criteria. A keyword match alone does not establish eligibility.")
    return result


def recommend(records, profile, open_only=True):
    schemes, vacancies = [], []
    for record in records:
        if record.kind == "scheme":
            schemes.append(evaluate_scheme(record, profile))
        elif record.kind == "vacancy":
            result = evaluate_vacancy(record, profile)
            if not open_only or result.status == "open":
                vacancies.append(result)
    # Favor records with no recorded conflict, then strong relevance signals.
    rank = lambda r: (bool(r.conflicts), not r.relevance_signal, -r.score, r.record.id)
    return sorted(schemes, key=rank), sorted(vacancies, key=rank)

