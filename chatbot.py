import json
import os
import random
from datetime import datetime
import joblib


# 1. Load trained model and vectorizer
model = joblib.load("models/intent_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# 2. Load intents dataset
with open("dataset/intent.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# 3. Configuration
CONFIDENCE_THRESHOLD = 0.12


# 4. Conversation memory
conversation_context = {
    "previous_intent": None,
    "previous_user_message": None,
    "previous_bot_response": None
}


# 5. Session logger
class SessionLogger:

    def __init__(self, log_dir="logs"):

        os.makedirs(log_dir, exist_ok=True)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(log_dir, f"chat_session_{self.session_id}.json")
        self.history = []
        self._save()

    def record(self, user_message, intent, confidence, bot_response, is_context=False):

        self.history.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "user_message": user_message,
            "intent": intent,
            "confidence": round(float(confidence), 3),
            "is_context": is_context,
            "bot_response": bot_response
        })
        self._save()

    def _save(self):

        payload = {
            "session_id": self.session_id,
            "total_turns": len(self.history),
            "history": self.history
        }
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)


# 6. Fallback response
def fallback_response():

    return "Sorry, I couldn't understand your question. Could you rephrase it?"


# 7. Identify whether the message is a follow-up
def is_followup(message):

    message_lower = message.lower().strip()

    explicit_topics = {
        "programming", "ai", "artificial", "intelligence",
        "cybersecurity", "security", "education", "healthcare",
        "interview", "sports", "travel", "music", "movies"
    }
    for intent in data.get("intents", []):
        for part in intent.get("tag", "").split("_"):
            if len(part) > 2:
                explicit_topics.add(part.lower())

    tokens = {
        "".join(ch for ch in tok if ch.isalnum())
        for tok in message_lower.split()
    }
    if tokens & explicit_topics:
        return False

    followup_phrases = [
        "what are its",
        "what is its",
        "how many types",
        "types of it",
        "types of them",
        "where is it",
        "where are they",
        "why is it",
        "how does it",
        "how is it",
        "how can it",
        "what about it",
        "tell me more",
        "explain more",
        "more information",
        "give more details",
        "and its",
        "also its"
    ]

    return any(phrase in message_lower for phrase in followup_phrases)


# 8. Find the intent from the dataset
def get_intent_data(tag):

    for intent in data["intents"]:

        if intent["tag"] == tag:
            return intent

    return None


# 9. Generate a context-aware response
def get_followup_response(message, intent):

    message = message.lower()
    responses = intent["responses"]

    if "type" in message:
        for kw in ("type", "types"):
            type_matches = [r for r in responses if kw in r.lower()]
            if type_matches:
                return random.choice(type_matches)

        category_clues = [
            "narrow", "procedural", "object-oriented", "network security",
            "formal education", "behavioral", "technical", "category", "categories"
        ]
        category_matches = [
            r for r in responses if any(clue in r.lower() for clue in category_clues)
        ]
        if category_matches:
            return random.choice(category_matches)

    elif any(word in message for word in ["where", "use", "used", "application"]):
        use_matches = [
            r for r in responses if any(k in r.lower() for k in ["used", "use", "application"])
        ]
        if use_matches:
            return random.choice(use_matches)

    elif any(word in message for word in ["benefit", "advantage", "important", "importance", "achieve"]):
        benefit_matches = [
            r for r in responses
            if any(k in r.lower() for k in ["benefit", "advantage", "important", "promote", "improve", "achieve"])
        ]
        if benefit_matches:
            return random.choice(benefit_matches)

    elif any(word in message for word in ["more", "details", "explain"]):
        if responses:
            return max(responses, key=len)

    return (
        f"I remember we were discussing {intent['tag'].replace('_', ' ')}. "
        "However, I don't have enough information to answer that specific "
        "follow-up question yet."
    )


# 10. Main chatbot response function
def get_response(user_input):

    # Check for follow-up questions first
    if is_followup(user_input):

        previous_intent = conversation_context["previous_intent"]

        if previous_intent:

            intent = get_intent_data(previous_intent)

            if intent is None:
                return fallback_response(), "fallback", 0.0, False

            response = get_followup_response(user_input, intent)

            conversation_context["previous_user_message"] = user_input
            conversation_context["previous_bot_response"] = response

            print("Context Intent:", previous_intent)

            return response, previous_intent, 1.0, True

        return fallback_response(), "fallback", 0.0, False

    # Convert input into numerical features
    input_vector = vectorizer.transform([user_input])

    # Predict probabilities
    probabilities = model.predict_proba(input_vector)[0]

    # Find the most probable intent
    predicted_index = probabilities.argmax()

    predicted_intent = model.classes_[predicted_index]

    confidence = float(probabilities[predicted_index])

    print("Predicted Intent:", predicted_intent)
    print("Confidence:", round(confidence, 3))

    # Confidence check
    if confidence < CONFIDENCE_THRESHOLD:

        return fallback_response(), "fallback", confidence, False

    # Find corresponding intent
    intent = get_intent_data(predicted_intent)

    if intent is None:
        return fallback_response(), "fallback", confidence, False

    # Generate response (avoid "types" answers unless the user asked about types)
    responses = intent["responses"]
    if "type" not in user_input.lower():
        non_type_responses = [
            r for r in responses
            if not any(k in r.lower() for k in ["different types", "types of"])
        ]
        if non_type_responses:
            responses = non_type_responses

    response = random.choice(responses)

    # Update conversation memory
    conversation_context["previous_intent"] = predicted_intent
    conversation_context["previous_user_message"] = user_input
    conversation_context["previous_bot_response"] = response

    return response, predicted_intent, confidence, False


# 11. Console chatbot
if __name__ == "__main__":

    logger = SessionLogger()

    print("================================")
    print("       Smart AI Chatbot")
    print("================================")
    print("Type 'exit' to stop chatting.")
    print("Type 'reset' to clear conversation context.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            end_msg = "Conversation ended!"
            print(f"Chatbot: {end_msg}")
            print(f"Session log saved to: {logger.filepath}")
            logger.record(user_input, "system_exit", 1.0, end_msg, False)
            break

        if user_input.lower() == "reset":

            conversation_context = {
                "previous_intent": None,
                "previous_user_message": None,
                "previous_bot_response": None
            }

            reset_msg = "Conversation context cleared!"
            print(f"Chatbot: {reset_msg}\n")
            logger.record(user_input, "system_reset", 1.0, reset_msg, False)
            continue

        if not user_input:
            print("Chatbot: Please enter something.\n")
            continue

        response, logged_intent, conf_score, is_ctx = get_response(user_input)

        print("Chatbot:", response)
        print()
        logger.record(user_input, logged_intent, conf_score, response, is_ctx)