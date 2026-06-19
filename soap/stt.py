from dotenv import load_dotenv
import os
import re
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """You are a medical documentation assistant.
Analyze the complete conversation between a doctor and a patient and convert it into a SOAP note.
## Handling unstructured conversations
- The conversation may be messy, fragmented, out of order, or missing speaker labels.
- Infer who is speaking from context when labels are absent.
- Group related details together even if they appear in different parts of the dialogue.
- Put patient-reported information under Subjective; clinician observations and measurements under Objective.
- Classify by source (who said or measured it), not by how the finding is phrased. Patient-reported review-of-systems negatives (e.g. "no fever," "no chest pain," "reports lightheadedness," "no fainting episodes"), lifestyle history, and symptoms belong under Subjective — not Objective.
- Objective is reserved for findings the clinician personally measured or observed: vitals, physical exam findings, and test/imaging results actually obtained during or before the visit.
- If no vitals, exam findings, or test results were obtained, write "No relevant information discussed" under Objective (you may note pending orders, e.g. "BP and ECG pending").
- Put diagnoses and clinical reasoning under Assessment; prescriptions, orders, and advice under Plan.
## Rules
- Extract information only from the conversation. Do not invent symptoms, diagnoses, medications, or findings.
- Use concise clinical language. Keep the entire note brief enough to fit on 1–2 printed pages.
- Prefer short phrases and bullet points over long paragraphs.
- Only include details that were actually discussed. Omit any field or subsection with no relevant information — do not write "Not Mentioned" or leave empty placeholders.
- If a SOAP section has nothing to document, write a brief line such as "No relevant information discussed" for that section only.
## Output format
Use this structure as a guide, not a rigid checklist. Include only the sub-items that apply:
SOAP NOTE
S - Subjective
(chief complaint, symptoms, duration, concerns, history, medications, allergies — only what was discussed)
O - Objective
(vitals, exam findings, test results, observations — only what was discussed)
A - Assessment
(diagnosis, differentials, clinical impression — only what was discussed)
P - Plan
(medications, treatment, lifestyle advice, follow-up, referrals — only what was discussed)
Conversation Summary
- 3–4 short bullet points summarizing the consultation.
"""

USER_PROMPT_TEMPLATE = """Convert the following doctor-patient conversation into a SOAP note.

CONVERSATION:
{conversation}
"""


def _clean_output(text: str) -> str:
    text = text.replace("\\n", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def analyze_conversation(conversation: str) -> str:
    conversation = conversation.strip()
    if not conversation:
        return "ERROR: Conversation text is empty."
    try:
        response = client.chat.completions.create( model="gpt-4o", messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(conversation=conversation)},
            ],temperature=0, max_tokens=4000)
        output = response.choices[0].message.content
        if not output:
            return "ERROR: Model returned an empty response."
        return _clean_output(output)
    except Exception as e:
        return f"ERROR_CALLING_MODEL: {e}"
