from flask import Flask, render_template, request
import pickle
import string
import nltk
from nltk.corpus import stopwords
import matplotlib.pyplot as plt
import os

nltk.download('stopwords')

model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))

# Clean text
def clean_text(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    text = ''.join([c for c in text if not c.isdigit()])
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# Extract email body from Gmail-style format
def extract_email_content(msg):
    parts = msg.split('|')
    if len(parts) > 1:
        return parts[-1]
    return msg

# Email type detection
def get_email_type(text):
    text = text.lower()
    if any(word in text for word in ["win","free","offer","prize","click","reward"]):
        return "Promotion 💰"
    elif any(word in text for word in ["meeting","project","deadline","report"]):
        return "Work 💼"
    elif any(word in text for word in ["hey","hello","bro","friend","hi"]):
        return "Personal 👤"
    else:
        return "General 📄"

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    messages = request.form.get('message')
    file = request.files.get('file')

    message_list = []

    # File input
    if file and file.filename.strip() != "":
        try:
            content = file.read().decode('utf-8')
            message_list = content.split('\n')
        except:
            return "❌ Invalid file format"
    elif messages and messages.strip() != "":
        message_list = messages.split('\n')
    else:
        return "⚠️ Enter messages or upload file"

    spam_dict = {}
    ham_dict = {}
    spam_count = 0
    ham_count = 0

    for msg in message_list:
        if msg.strip() == "":
            continue

        # Extract body only
        content = extract_email_content(msg)

        cleaned = clean_text(content)
        vectorized = vectorizer.transform([cleaned])

        result = model.predict(vectorized)[0]
        proba = model.predict_proba(vectorized)[0]

        email_type = get_email_type(content)

        if result == 1:
            spam_count += 1
            formatted = f"{msg} ({proba[1]*100:.2f}%)"
            spam_dict.setdefault(email_type, []).append(formatted)
        else:
            ham_count += 1
            formatted = f"{msg} ({proba[0]*100:.2f}%)"
            ham_dict.setdefault(email_type, []).append(formatted)

    # Create chart
    if not os.path.exists("static"):
        os.makedirs("static")

    plt.figure()
    sizes = [spam_count, ham_count] if (spam_count+ham_count)>0 else [1,1]
    labels = ['Spam', 'Ham']

    plt.pie(sizes, labels=labels, autopct='%1.1f%%')
    plt.title("Spam vs Ham Distribution")

    chart_path = "static/chart.png"
    plt.savefig(chart_path)
    plt.close()

    return render_template(
        'index.html',
        spam_dict=spam_dict,
        ham_dict=ham_dict,
        spam_count=spam_count,
        ham_count=ham_count,
        chart=chart_path
    )

if __name__ == "__main__":
    app.run(debug=True)