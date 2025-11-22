import pandas as pd
from transformers import pipeline
import re


df = pd.read_csv("data/small.csv")

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

TAG_GROUPS = {
    "CUST_A": ["access_issue", "workflow_issue", "status_bug"],
    "CUST_B": ["automation_bug", "tagging_issue", "billing"],
    "CUST_C": ["analytics_issue", "performance", "setup_help"],
    "CUST_D": ["mail_merge_issue", "user_management", "feature_request"]
}

BOOST_KEYWORDS = {
    "access_issue": ["access", "permission", "denied", "permissions"],
    "workflow_issue": ["rule", "workflow", "auto-assign", "trigger"],
    "status_bug": ["pending", "stuck"],

    "automation_bug": ["automation", "duplicate tasks"],
    "tagging_issue": ["tags", "tagging"],
    "billing": ["billing", "invoice", "charged"],

    "analytics_issue": ["csat", "analytics", "scores"],
    "performance": ["delay", "loading slow", "slow"],
    "setup_help": ["setup", "configure", "guide"],

    "mail_merge_issue": ["mail merge", "csv"],
    "user_management": ["add user", "authorization", "new user"],
    "feature_request": ["feature request", "please consider"]
}

def keyword_score(email_text, tag):
    """Return a strong score if keywords match."""
    text = email_text.lower()
    for kw in BOOST_KEYWORDS.get(tag, []):
        if kw in text:
            return 0.95  
    return 0.0

def classify_email(email_text, allowed_tags):
     
    keyword_scores = {tag: keyword_score(email_text, tag) for tag in allowed_tags}

    for tag, score in keyword_scores.items():
        if score > 0.9:
            return tag, score, "keyword_boost"

    bart_out = classifier(
        email_text,
        candidate_labels=allowed_tags,
        multi_label=False
    )

    bart_scores = dict(zip(bart_out["labels"], bart_out["scores"]))

    final_scores = {}
    for tag in allowed_tags:
        final_scores[tag] = bart_scores.get(tag, 0) * 0.7 + keyword_scores.get(tag, 0) * 0.3

    best_tag = max(final_scores, key=final_scores.get)
    return best_tag, final_scores[best_tag], "hybrid"

results = []

for _, row in df.iterrows():
    email_text = f"{row['subject']} {row['body']}"
    allowed = TAG_GROUPS[row["customer_id"]]
    pred, conf, source = classify_email(email_text, allowed)

    results.append([
        row["email_id"],
        row["tag"],
        pred,
        round(conf, 4),
        allowed,
        source
    ])

out = pd.DataFrame(results, columns=[
    "email_id", "ground_truth", "predicted", "confidence", "allowed_tags", "source"
])

out.to_csv("part_a_results.csv", index=False)
print("\n✔ Part A Completed → part_a_results.csv generated\n")
