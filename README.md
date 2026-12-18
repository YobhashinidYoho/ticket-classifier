# Customer Support Ticket Classifier
Classifies support tickets by category and priority.

## Data Description

**Source:**    Synthetic dataset built by me with Python (template - based, no real customer data).
The code is in '01_dataset.ipynb' (random seed 42, so it can be re-created).

**Size:**    800 tickets generated, 660 left after removing duplicates.

**Columns:**    'text' (ticket message), 'category' (Billing / Technical / Account), 'priority' (High / Medium / Low).

**Cleaning:**    lowercase, trim spaces, remove duplicate texts.

**Class balance:**
- Category : Account 235, Technical 215, Billing 210 (fairly balanced)
- Priority : Medium 250, Low 221, High 189 (Medium is the biggest, High is the smallest)

**Split:**    70 / 15 /15 (train 462, validation 99, test 99), stratified on category and priority together. Files are in the 'data/' folder.

**Limitation:**    The tickets are made from templates, so they are cleaner than real tickets. Priority is linked to words like "urgent", and 15% of the priority labels are random on purpose (to look like subjective real labels), so real-world accuracy will be lower.



## Ticket Classifier API
Predicts the category (Billing / Technical / Account) and priority (High / Medium / Low) of a support ticket.
Model : TF-IDF + Logistic Regression (in 'models/'), as accurate as DistilBERT here but much faster.

### Run

'''
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app:app --reload
'''
open 'http://127.0.0.1:8000/docs' to try it in the browser.

### Endpoints
- 'GET /health' returns '{"status" : "ok"}'
- 'POST /predict' takes one ticket and returns category, priority and confidence
- 'POST /predict-batch' takes a list of tickets
- Empty or missing 'text' returns '422'

### Example curl (Windows CMD)
'''
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"I was charged twice\"}"
'''

Response : '{"category" : "Billing", "priority" : "Low", "confidence" : 0.99}'

### Tests
'''
python -m pytest -v
'''