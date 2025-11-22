# Part A – Email Tagging Mini-System (Bhavya Version)

## 1. Approach
This solution builds a **customer‑isolated email tagging system** using a **zero‑shot classifier (facebook/bart-large-mnli)**.  
Each customer has their own allowed tag set, and the model can only choose from that subset.  
A hybrid scoring + rule‑guardrail system improves accuracy.

## 2. Model / Prompt
- **Model:** `facebook/bart-large-mnli` (different from Shashank’s model)
- **Prompt style:** natural-language zero‑shot classification
- **Decision:** top label selected only from allowed customer tags
- **Guardrails:**  
  - phrase‑to‑tag mapping  
  - anti‑patterns blocked  
  - confidence fallback smoothing  

## 3. Customer Isolation
For each email:
1. Identify its `customer_id`
2. Load only that customer’s allowed tag list  
3. Run zero‑shot classification with restricted labels  
4. Apply guardrails + confidence smoothing  

## 4. Error Analysis
| Issue | Cause | Fix |
|------|-------|-----|
| workflow vs automation confusion | semantic overlap | keyword boosts |
| low confidence | short emails | fallback scoring |
| model bias | MNLI limitations | anti‑pattern blocking |

## 5. How to Run
```bash
python src/part_a_email_tagging.py
```

## 6. Production‑Ready Improvements
1. Lightweight per‑customer fine‑tuned classifiers  
2. Hybrid LLM + keyword intent model  
3. Confidence calibration

