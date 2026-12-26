import json
import re

from datasets import load_dataset


# These are the six categories we'll explore first.
ROLES = [
    "Data Scientist",
    "Machine Learning Engineer",
    "Security Specialist",
    "System Administrator",
    "Networking Specialist",
    "DB Administrator",
]


def make_input(profile):
    """Build model input from selected career-related fields."""
    parts = []

    # Add skill names.
    for skill in profile.get("skills") or []:
        if isinstance(skill, dict):
            name = skill.get("skill_name")
            if isinstance(name, str):
                parts.append(name)

    # Add experience descriptions, excluding job and company names.
    for experience in profile.get("experiences") or []:
        if isinstance(experience, dict):
            description = experience.get("description")
            if isinstance(description, str):
                parts.append(description)

    # Add project summaries and technologies, excluding project roles.
    for project in profile.get("projects") or []:
        if isinstance(project, dict):
            summary = project.get("summary")
            if isinstance(summary, str):
                parts.append(summary)

            for technology in project.get("used_technologies") or []:
                if isinstance(technology, str):
                    parts.append(technology)

    text = " ".join(parts)

    # Remove exact occurrences of the selected category names.
    for role in ROLES:
        pattern = r"(?<!\w)" + re.escape(role) + r"(?!\w)"
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)

    return re.sub(r"\s+", " ", text).strip()


if __name__ == "__main__":
    dataset = load_dataset(
        "sukhrobnurali/resume-parsing-vision",
        split="train",
    ).select_columns(["desired_position", "ground_truth"])

    # Find one example in our selected categories.
    for row in dataset:
        if row["desired_position"] in ROLES:
            profile = json.loads(row["ground_truth"])
            text = make_input(profile)

            print("Label:", row["desired_position"])
            print("\nPrepared input, first 1,000 characters:")
            print(text[:1000])
            break