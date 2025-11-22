import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

sentiment_pipe = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer
)

LABEL_MAP = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

emails = [
    "The product crashed twice today. Please fix this asap.",
    "Thank you for the quick help, everything works great now!",
    "I'm not sure what's happening but the dashboard looks different.",
    "This is extremely frustrating. Nothing loads.",
    "Appreciate your team's support as always.",
    "Could you please guide me through the new update?",
    "Our billing seems incorrect again. Very disappointing.",
    "Great improvement in performance after the last release.",
    "Notifications are delayed but it's manageable.",
    "Your system deleted our work. This is unacceptable."
]

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

t5_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
t5_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

def run_t5(prompt):
    inputs = t5_tokenizer(prompt, return_tensors="pt")
    outputs = t5_model.generate(
        **inputs, 
        max_new_tokens=40, 
        num_beams=4,
        no_repeat_ngram_size=2
    )
    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

rows = []

for idx, email in enumerate(emails, 1):

    raw = sentiment_pipe(email)[0]
    raw_label = raw["label"]
    label_id = int(raw_label.split("_")[-1])  # label_0 → 0
    sentiment = LABEL_MAP[label_id]
    confidence = round(raw["score"] * 100, 2)

    prompt_v1 = f"""
Explain the emotional tone of this customer email in one short sentence.

Email: {email}

Return only the explanation.
"""
    v1_reason = run_t5(prompt_v1)

    prompt_v2 = f"""
Describe the customer's emotional state clearly in one sentence.

Email: {email}

Return ONLY the sentence.
"""
    v2_reason = run_t5(prompt_v2)

    # Save
    rows.append([idx, email, sentiment, confidence, v1_reason, v2_reason])


df = pd.DataFrame(rows, columns=[
    "email_id", "email", "sentiment", "confidence", "v1_reason", "v2_reason"
])

df.to_csv("part_b_results.csv", index=False)
print("\n✔ Part B Completed → part_b_results.csv generated\n")
